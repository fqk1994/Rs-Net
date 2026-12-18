#!/usr/bin/env python
"""P-guided moveout -> RSNet P/S inference -> inverse moveout, for one gather."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import segyio

from rsnet.tools.inference_ps_sgy import (
    build_parser, load_inference_model, read_sgy, tiled_inference, write_sgy,
)
from rsnet.utils.p_flatten import (
    MoveoutTransform, estimate_p_arrival_curve, estimate_p_slope, read_p_curve,
)


def parse_args(argv=None):
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(patch_size=256, overlap=128, batch_size=2, suffix='rsnet_ps_flatten')
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--p-slope', type=float, help='Signed P slope in samples/original trace; '
                        'positive means later arrivals at larger trace indices.')
    choice.add_argument('--p-curve', type=Path, help='.npy vector or CSV trace,sample; '
                        'zero-based, samples relative to start of record; covers every trace.')
    parser.add_argument('--auto-method', choices=('arrival', 'slope'), default='arrival',
                        help='arrival tracks the first strong coherent P onset; slope estimates '
                             'one dominant linear dip from all selected P samples.')
    parser.add_argument('--auto-max-slope', type=float, default=8.0)
    parser.add_argument('--auto-time-window', type=int, nargs=2, metavar=('START', 'STOP'),
                        help='Time samples [start,stop) used to estimate slope from baseline P.')
    parser.add_argument('--sampling-x', type=int, default=2,
                        help='Infer every trace phase separately; 2 processes 0,2,4... and 1,3,5... '
                             'then interleaves all traces. 1 disables slope amplification.')
    parser.add_argument('--guard-samples', type=int, default=64)
    parser.add_argument('--max-expansion', type=float, default=4.0,
                        help='Maximum padded/original time length; guards against wrong pick units.')
    parser.add_argument('--compare-baseline', action=argparse.BooleanOptionalAction, default=False,
                        help='Also run and save ordinary RSNet outputs (automatic mode always does).')
    parser.add_argument('--save-flattened', action=argparse.BooleanOptionalAction, default=False,
                        help='Save padded input/P/S in an NPZ, with explicit transformed coordinates.')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args(argv)
    if args.sampling_x < 1:
        parser.error('--sampling-x must be >= 1')
    if args.guard_samples < 0:
        parser.error('--guard-samples must be >= 0')
    if not np.isfinite(args.max_expansion) or args.max_expansion < 1:
        parser.error('--max-expansion must be finite and >= 1')
    if args.p_slope is not None and not np.isfinite(args.p_slope):
        parser.error('--p-slope must be finite')
    if not np.isfinite(args.auto_max_slope) or args.auto_max_slope <= 0:
        parser.error('--auto-max-slope must be finite and > 0')
    return args


def infer_time_trace(model, data, *, model_axes='time_trace', **tile_options):
    volume = data if model_axes == 'time_trace' else data.T
    p, s, all_sub = tiled_inference(model, np.ascontiguousarray(volume), **tile_options)
    if p is not None and model_axes == 'trace_time':
        p, s = p.T, s.T
        if all_sub is not None:
            all_sub = {i: (a.T, b.T) for i, (a, b) in all_sub.items()}
    return p, s, all_sub


def infer_trace_phases(model, flattened, sampling_x, **tile_options):
    """Preserve all phases, including a short last phase when nx % stride != 0."""
    if not 1 <= sampling_x <= flattened.shape[1]:
        raise ValueError('sampling_x must be between 1 and the number of traces.')
    p, s = np.empty_like(flattened), np.empty_like(flattened)
    all_sub = None
    for phase in range(sampling_x):
        print(f'Flattened trace phase {phase + 1}/{sampling_x}', flush=True)
        pp, ss, subs = infer_time_trace(model, flattened[:, phase::sampling_x], **tile_options)
        if pp is None:
            return None, None, None
        p[:, phase::sampling_x], s[:, phase::sampling_x] = pp, ss
        if subs is not None:
            if all_sub is None:
                all_sub = {i: (np.empty_like(p), np.empty_like(s)) for i in subs}
            if set(subs) != set(all_sub):
                raise RuntimeError('Model subnet count changed between phases.')
            for i, (pi, si) in subs.items():
                all_sub[i][0][:, phase::sampling_x] = pi
                all_sub[i][1][:, phase::sampling_x] = si
    return p, s, all_sub


def relative_l2(error, reference):
    return float(np.linalg.norm(np.asarray(error, dtype=np.float64).ravel()) /
                 max(np.linalg.norm(np.asarray(reference, dtype=np.float64).ravel()), 1e-30))


def save_comparison(path, original, baseline, flat_input, flat_p, flat_s, restored_p, restored_s,
                    p_curve=None, flat_reference_sample=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = []
    if baseline is not None:
        rows.append(((original, baseline[0], baseline[1]),
                     ('Original input', 'Baseline P', 'Baseline S'), 'Original time sample'))
    rows.extend([
        ((flat_input, flat_p, flat_s), ('P-flattened input', 'P in flattened coordinates',
                                      'S in flattened coordinates'), 'Flattened time sample'),
        ((original, restored_p, restored_s), ('Original input', 'Flatten -> RSNet -> restore: P',
                                            'Flatten -> RSNet -> restore: S'), 'Original time sample'),
    ])
    vmax = float(np.percentile(np.abs(original), 99)) or 1.0
    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 4.2 * len(rows)), squeeze=False,
                             constrained_layout=True)
    for row, (arrays, titles, ylabel) in enumerate(rows):
        for col, (data, title) in enumerate(zip(arrays, titles)):
            nt, nx = data.shape
            display = data[::max(1, int(np.ceil(nt / 1500))), ::max(1, int(np.ceil(nx / 600)))]
            axes[row, col].imshow(display, cmap='seismic', vmin=-vmax, vmax=vmax,
                                  aspect='auto', interpolation='nearest',
                                  extent=(-0.5, nx - 0.5, nt - 0.5, -0.5))
            axes[row, col].set(title=title, xlabel='Original trace index', ylabel=ylabel)
        if p_curve is not None:
            curve = (np.full_like(p_curve, flat_reference_sample) if ylabel.startswith('Flattened')
                     else p_curve)
            axes[row, 0].plot(np.arange(len(curve)), curve, color='#00aa44', linewidth=1,
                              label='P alignment curve')
            axes[row, 0].legend(loc='lower left', fontsize=8)
    fig.suptitle('Shared amplitude scale; reconstruction error is not separation accuracy')
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    started = time.monotonic()
    print(f'Loading SGY: {args.input_sgy}', flush=True)
    data = np.ascontiguousarray(read_sgy(args.input_sgy).T)
    if not data.size or not np.isfinite(data).all():
        raise ValueError('Input must contain finite, nonempty data.')
    if args.sampling_x > data.shape[1]:
        raise ValueError('--sampling-x exceeds the input trace count.')
    with segyio.open(args.input_sgy, 'r', ignore_geometry=True) as src:
        if int(src.format) not in (1, 5):
            raise ValueError('Use float32 IBM/IEEE SEG-Y (format 1/5) to preserve predicted amplitudes.')
        dt_us = int(src.bin[segyio.BinField.Interval])
    print(f'Input time x trace: {data.shape}; sampling_x={args.sampling_x}', flush=True)

    # Validate manual curves and expansion before loading the large checkpoint.
    auto = args.p_slope is None and args.p_curve is None
    transform = None
    if not auto:
        curve = (read_p_curve(args.p_curve, data.shape[1]) if args.p_curve is not None else
                 args.p_slope * np.arange(data.shape[1], dtype=np.float64))
        curve_info = ({'source': 'manual curve', 'path': str(args.p_curve.resolve())}
                      if args.p_curve is not None else
                      {'source': 'manual slope', 'slope_samples_per_trace': args.p_slope})
        transform = MoveoutTransform.create(data.shape, curve, args.guard_samples, args.max_expansion)

    model, patch_size, overlap, model_info = load_inference_model(args)
    tile_options = dict(patch_size=patch_size, overlap=overlap, device=args.device,
                        subnet_idx=args.subnet_idx, p_ch=args.p_channel, s_ch=args.s_channel,
                        batch_size=args.batch_size, debug_once=args.debug_once,
                        model_axes=args.model_axes)
    baseline = None
    if auto or args.compare_baseline:
        print('Running ordinary RSNet baseline / preliminary P estimate.', flush=True)
        bp, bs, _ = infer_time_trace(model, data, **tile_options)
        if bp is None:
            print('Debug-only run, exit.')
            return
        baseline = (bp, bs)
    if auto:
        if args.auto_method == 'arrival':
            curve, curve_info = estimate_p_arrival_curve(
                baseline[0], args.auto_max_slope, args.auto_time_window)
            print(f'P arrival curve: {curve_info["accepted_traces"]}/{data.shape[1]} accepted traces; '
                  f'median slope={curve_info["median_slope_samples_per_trace"]:.5f}', flush=True)
        else:
            slope, curve_info = estimate_p_slope(baseline[0], args.auto_max_slope, args.auto_time_window)
            print(f'Estimated dominant P slope: {slope:.5f} samples/trace; '
                  f'weighted MAD={curve_info["weighted_mad_samples_per_trace"]:.5f}', flush=True)
            if curve_info['weighted_mad_samples_per_trace'] > 0.5:
                print('[warn] P dips vary substantially; a single linear flattening may be unsuitable. '
                      'Inspect the preview or provide --p-curve.', flush=True)
            curve = slope * np.arange(data.shape[1], dtype=np.float64)
        transform = MoveoutTransform.create(data.shape, curve, args.guard_samples, args.max_expansion)

    print(f'Flattening to {transform.flat_shape}; running frozen RSNet then inverse moveout.', flush=True)
    flat_input = transform.flatten(data)
    roundtrip = transform.restore(flat_input)
    transform_error = relative_l2(roundtrip - data, data)
    if transform_error > 2e-5:
        raise RuntimeError(f'Forward/inverse moveout failed: relative L2={transform_error:.3e}')
    del roundtrip
    flat_p, flat_s, all_sub = infer_trace_phases(
        model, flat_input, args.sampling_x, save_all=args.save_all_subnets, **tile_options)
    if flat_p is None:
        print('Debug-only run, exit.')
        return
    p, s = transform.restore(flat_p), transform.restore(flat_s)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input_sgy).stem + ('_' + args.suffix if args.suffix else '')
    outputs = {}

    def save_pair(label, p_field, s_field):
        paths, stored = [], []
        for channel, field in (('p', p_field), ('s', s_field)):
            path = output / f'{stem}{label}_{channel}.sgy'
            write_sgy(field.T, args.input_sgy, str(path))
            reread = read_sgy(str(path)).T
            np.testing.assert_allclose(reread, field, rtol=2e-6, atol=1e-10)
            paths.append(str(path.resolve()))
            stored.append(reread)
        outputs[label.strip('_') or 'flattened_restored'] = paths
        return stored

    stored_p, stored_s = save_pair('', p, s)
    if baseline is not None:
        save_pair('_baseline', *baseline)
    if all_sub is not None:
        for index, (pi, si) in all_sub.items():
            save_pair(f'_subnet{index}', transform.restore(pi), transform.restore(si))
    curve_path = output / f'{stem}_moveout.csv'
    np.savetxt(curve_path, np.column_stack((np.arange(data.shape[1]),
                transform.curve_samples, transform.shifts_samples)), delimiter=',',
                header='trace,p_curve_sample,shift_samples', comments='', fmt=['%d', '%.12g', '%.12g'])
    outputs['moveout'] = str(curve_path.resolve())
    if args.save_flattened:
        flat_path = output / f'{stem}_flattened.npz'
        np.savez_compressed(flat_path, input=flat_input, p=flat_p, s=flat_s,
                            p_curve_samples=transform.curve_samples,
                            shifts_samples=transform.shifts_samples,
                            guard_samples=transform.guard,
                            original_shape_time_trace=np.array(data.shape))
        outputs['flattened_npz'] = str(flat_path.resolve())
    if not args.no_plot:
        plot_path = output / f'{stem}_comparison.png'
        display_curve = curve if args.p_curve is not None or (auto and args.auto_method == 'arrival') else None
        save_comparison(plot_path, data, baseline, flat_input, flat_p, flat_s, p, s,
                        p_curve=display_curve, flat_reference_sample=float(curve.max()) + transform.guard)
        outputs['comparison_plot'] = str(plot_path.resolve())
    report = {
        'input_sgy': str(Path(args.input_sgy).resolve()),
        'checkpoint': str(Path(args.ckpt).resolve()), **model_info,
        'device': args.device, 'model_axes': args.model_axes,
        'shape_time_trace': list(data.shape), 'sample_interval_us': dt_us,
        'patch_size': patch_size, 'overlap': overlap, 'batch_size': args.batch_size,
        'p_channel': args.p_channel, 's_channel': args.s_channel, 'subnet_idx': args.subnet_idx,
        'normalization': 'per-patch input max-abs, shared by P/S, restored before Hann blending',
        'p_curve_estimation': curve_info, 'transform': transform.metadata(),
        'sampling_x': args.sampling_x,
        'sampling_formula': 'network slope = sampling_x * (original slope - P slope); '
                            'all original trace phases inferred and interleaved',
        'transform_roundtrip_relative_l2': transform_error,
        'sgy_roundtrip_verified': True,
        'reconstruction_relative_l2': relative_l2(stored_p.astype(np.float64) + stored_s - data, data),
        'outputs': outputs,
        'limitations': [
            'Frozen model trained on original coordinates; flattening can improve or degrade separation.',
            'A common time shift changes slope origin, not the P/S slope difference. sampling_x scales '
            'the slope difference seen by each phase, with possible spatial aliasing.',
            'One continuous gather in original trace order; split distinct gathers before use.',
            'One time-curve per trace cannot flatten multiple P events with different moveouts.',
            'P+S reconstruction and transform reversibility do not measure P/S separation accuracy.',
        ],
        'reference': 'https://github.com/geolxb/openWFS (moveout / sampling_x concepts; independent implementation)',
        'elapsed_seconds': time.monotonic() - started,
    }
    if baseline is not None:
        report['baseline_reconstruction_relative_l2'] = relative_l2(
            baseline[0].astype(np.float64) + baseline[1] - data, data)
        report['change_vs_baseline_relative_l2'] = {
            'p': relative_l2(p - baseline[0], baseline[0]),
            's': relative_l2(s - baseline[1], baseline[1])}
    report_path = output / f'{stem}_inference.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved P/S (original coordinates): {outputs["flattened_restored"]}', flush=True)
    print(f'Moveout roundtrip L2: {transform_error:.3e}; report: {report_path}', flush=True)


if __name__ == '__main__':
    main()
