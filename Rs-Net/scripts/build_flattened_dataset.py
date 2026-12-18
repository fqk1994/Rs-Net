"""Rebuild the current PS dataset in one shared, reversible P moveout frame.

Run with the project's scientific Python environment. Original gathers are read
only. The output is resumable per gather and never replaces the source dataset.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.io import loadmat, savemat

PROJECT = Path(__file__).resolve().parents[1]
if not (PROJECT / 'options').is_dir():
    PROJECT = Path(__file__).resolve().parents[1]
LOCAL_OPERATOR = Path(__file__).resolve().parent / 'p_flatten.py'
sys.path.insert(0, str(LOCAL_OPERATOR.parent if LOCAL_OPERATOR.is_file() else PROJECT / 'rsnet' / 'utils'))
from p_flatten import MoveoutTransform, estimate_p_arrival_curve

SIZE = 256
SOURCE = Path('./data/ps')
OUTPUT = Path('./data/ps_pflatten')
REGISTRY = Path('./data/model_splits.json')


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()


def norm(a):
    return float(np.sqrt(np.sum(np.square(a, dtype=np.float64))))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preflight(source, output):
    registry = read(REGISTRY)
    # Any reserved content hash is excluded, including complete gather hashes.
    reserved = set()
    def collect(value):
        if isinstance(value, dict):
            for v in value.values():
                collect(v)
        elif isinstance(value, list):
            for v in value:
                collect(v)
        elif isinstance(value, str) and len(value) == 64:
            reserved.add(value)
    collect(registry)
    gathers = read(source / 'gather_manifest.json')
    with (source / 'patch_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    by_gather = collections.defaultdict(list)
    for row in rows:
        by_gather[row['gather_id']].append(row)
    assert set(by_gather) == {g['id'] for g in gathers}
    assert len({r['sample_id'] for r in rows}) == len(rows)
    groups = {s: set() for s in ('train', 'val', 'test')}
    profiles = {s: set() for s in groups}
    for g in gathers:
        assert not reserved.intersection([g['parent_hash'], g['profile_hash'],
                                         g['source_file_sha256'], *g['wavelet_hashes']]), g['id']
        groups[g['split']].add(g['parent_hash'])
        profiles[g['split']].add(g['profile_hash'])
        for r in by_gather[g['id']]:
            assert r['split'] == g['split'] and r['source_gather_sha256'] == g['source_file_sha256']
            assert r['parent_hash'] == g['parent_hash']
        assert Path(g['file']).is_file()
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert not groups[a] & groups[b]
        assert not profiles[a] & profiles[b]
    recipe = {
        'source': str(source.resolve()), 'source_manifest_sha256': file_hash(source / 'patch_manifest.csv'),
        'source_gather_manifest_sha256': file_hash(source / 'gather_manifest.json'),
        'reservation_sha256': file_hash(REGISTRY), 'gathers': len(gathers), 'pairs': len(rows),
        'split_counts': dict(collections.Counter(r['split'] for r in rows)),
        'method': 'Shared padded fractional Fourier delay on P, S and P+S before patch extraction',
        'curve_reference': 'True synthetic P label; same first-strong-onset estimator as inference',
        'onset_fraction': .25, 'max_slope': 8., 'guard': 64, 'sampling_x': 1,
        'patch_size': SIZE, 'noise_added': False, 'component_gain_added': False,
        'selection': 'Preserve sample IDs, gather quotas and splits; reselect unique physical windows in flattened coordinates',
    }
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'dataset_recipe.json').exists():
        assert read(output / 'dataset_recipe.json') == recipe, 'Output belongs to another recipe'
    else:
        dump(output / 'dataset_recipe.json', recipe)
        shutil.copy2(REGISTRY, output / 'TEST_MODEL_RESERVATIONS_snapshot.json')
        shutil.copy2(source / 'patch_manifest.csv', output / 'source_patch_manifest.csv')
        shutil.copy2(source / 'gather_manifest.json', output / 'source_gather_manifest.json')
    return gathers, by_gather


def scan(source, output):
    gathers, _ = preflight(source, output)
    failed = []
    started = time.monotonic()
    for i, g in enumerate(gathers):
        folder = output / 'gathers' / g['id']
        folder.mkdir(parents=True, exist_ok=True)
        record = folder / 'curve.json'
        if record.exists():
            continue
        try:
            assert file_hash(g['file']) == g['source_file_sha256'], 'Source gather hash changed'
            assert file_hash(g['metadata_file']) == g['metadata_sha256'], 'Metadata hash changed'
            p = loadmat(g['file'], variable_names=['data_p'])['data_p']
            curve, info = estimate_p_arrival_curve(p, max_slope=8.)
            info['source'] = 'True synthetic P component of this same mixed gather; first strong coherent onset'
            info['limitation'] = 'First strong coherent P onset from synthetic truth; not a calibrated physical first break. One curve does not flatten all distinct P events.'
            tr = MoveoutTransform.create(p.shape, curve)
            np.save(folder / 'p_curve_samples.npy', curve)
            dump(record, {'gather_id': g['id'], 'source_sha256': g['source_file_sha256'],
                          'picker': info, 'transform': tr.metadata(),
                          'curve_sha256': file_hash(folder / 'p_curve_samples.npy')})
            print(f"scan {i+1}/{len(gathers)} {g['id']} span={np.ptp(curve):.2f} fit={info['onset_fit_median_abs_samples']:.2f} elapsed={time.monotonic()-started:.1f}s", flush=True)
        except Exception as error:
            failed.append({'gather_id': g['id'], 'error': repr(error)})
            print(f"SCAN_FAILED {g['id']}: {error}", flush=True)
    dump(output / 'curve_scan.json', {'gathers': len(gathers), 'failures': failed})
    assert not failed, failed


def bucket(f):
    return 'p_dominant' if f < .1 else 's_dominant' if f > .9 else 'mixed'


def integral_sums(image, ts, xs):
    integral = np.pad(np.asarray(image, dtype=np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    t = ts[:, None]
    x = xs[None, :]
    return integral[t + SIZE, x + SIZE] - integral[t, x + SIZE] - integral[t + SIZE, x] + integral[t, x]


def choose_windows(p, s, tr, old_rows):
    """Keep gather quotas; never accept empty Fourier-tail/padding windows."""
    xs = np.array(sorted(set(range(0, p.shape[1] - SIZE + 1, 64)) |
                         {p.shape[1] - SIZE} |
                         {int(r['trace_start_index']) for r in old_rows}))
    peak = max(float(np.abs(p).max()), float(np.abs(s).max()))
    # At least half of each window is inside the transported original record.
    # The energy floor also excludes padding containing only Fourier tails.
    y = np.arange(p.shape[0])[:, None]
    starts = tr.guard + tr.shifts_samples
    support = (y >= starts) & (y < starts + tr.original_shape[0])
    for stride in (32, 16, 8):
        ts = np.array(sorted(set(range(0, p.shape[0] - SIZE + 1, stride)) | {p.shape[0] - SIZE}))
        ep = np.maximum(integral_sums(np.square(p, dtype=np.float64), ts, xs), 0)
        es = np.maximum(integral_sums(np.square(s, dtype=np.float64), ts, xs), 0)
        fraction = es / np.maximum(ep + es, 1e-300)
        physical = integral_sums(support, ts, xs) / SIZE**2
        valid = ((ep + es) / SIZE**2 >= max(peak**2 * 1e-6, 1e-30)) & (physical >= .5)
        ti, xi = np.nonzero(valid)
        if len(ti) >= len(old_rows):
            break
    assert len(ti) >= len(old_rows), 'Insufficient nonempty unique windows; do not duplicate samples'
    ct, cx = ts[ti], xs[xi]
    cf = fraction[ti, xi]
    classes = np.array([bucket(f) for f in cf])
    available = np.ones(len(ti), dtype=bool)
    chosen = []
    for row in sorted(old_rows, key=lambda r: int(r['sample_id'])):
        x = int(row['trace_start_index'])
        target_t = int(row['time_start_index']) + tr.guard + np.median(tr.shifts_samples[x:x + SIZE])
        desired = bucket(float(row['s_signal_power_fraction']))
        mask = available & (classes == desired)
        if not mask.any():
            mask = available
        cost = ((ct - target_t) / SIZE)**2 + ((cx - x) / SIZE)**2
        idx = int(np.argmin(np.where(mask, cost, np.inf)))
        available[idx] = False
        chosen.append((row, int(ct[idx]), int(cx[idx]), float(physical[ti[idx], xi[idx]]), stride))
    return chosen


def build(source, output):
    gathers, groups = preflight(source, output)
    assert not read(output / 'curve_scan.json')['failures'], 'Resolve curve failures first'
    started = time.monotonic()
    for i, g in enumerate(gathers):
        folder = output / 'gathers' / g['id']
        if (folder / 'complete.json').exists():
            continue
        assert file_hash(g['file']) == g['source_file_sha256']
        mat = loadmat(g['file'], variable_names=['data_p', 'data_s', 'full_wavefield', 'dt', 'sensor_depths'])
        p, s = mat['data_p'], mat['data_s']
        assert p.dtype == s.dtype == np.float32 and list(p.shape) == g['shape']
        assert np.isfinite(p).all() and np.isfinite(s).all()
        assert abs(float(mat['dt'].squeeze()) - g['dt_s']) < 1e-10
        original_input = p + s
        # Augmented gathers store only P/S, exactly as expected by the current
        # training loader. Check a stored mixed field only when it exists.
        input_error = (norm(mat['full_wavefield'] - original_input) / max(norm(original_input), 1e-30)
                       if 'full_wavefield' in mat else None)
        assert input_error is None or input_error < 1e-5
        curve_path = folder / 'p_curve_samples.npy'
        info = read(folder / 'curve.json')
        assert file_hash(curve_path) == info['curve_sha256']
        tr = MoveoutTransform.create(p.shape, np.load(curve_path))
        fp, fs = tr.flatten(p), tr.flatten(s)
        direct_mix = tr.flatten(original_input)
        linearity = norm(direct_mix - (fp + fs)) / max(norm(direct_mix), 1e-30)
        roundtrip = {key: norm(tr.restore(flat) - original) / max(norm(original), 1e-30)
                     for key, flat, original in [('p', fp, p), ('s', fs, s)]}
        assert linearity < 2e-6 and max(roundtrip.values()) < 2e-6
        flat_curve, flat_pick = estimate_p_arrival_curve(fp, max_slope=8.)
        flat_pick['source'] = 'Flattened true synthetic P component; first strong coherent onset'
        flat_pick['limitation'] = 'Residual onset variability includes waveform interference and edge smoothing; not a separation accuracy metric.'
        flat_onset_span = float(np.ptp(flat_curve))
        flat_onset_std = float(np.std(flat_curve))
        # Save full padded fields: inverse transform must operate on these,
        # not on already cropped/independently shifted patches.
        np.save(folder / 'p_flat.npy', fp)
        np.save(folder / 's_flat.npy', fs)
        np.save(folder / 'input_flat.npy', fp + fs)
        np.save(folder / 'sensor_depths.npy', mat['sensor_depths'].ravel())
        indices = np.arange(p.shape[1])
        np.savetxt(folder / 'moveout.csv', np.column_stack((indices, tr.curve_samples,
                   tr.shifts_samples, tr.guard + tr.shifts_samples,
                   tr.guard + tr.shifts_samples + p.shape[0],
                   tr.curve_samples + tr.shifts_samples + tr.guard)), delimiter=',',
                   header='trace,p_arrival_sample,shift_samples,valid_start_flat,valid_stop_flat,p_arrival_flat', comments='')
        records = []
        for old, t, x, support, stride in choose_windows(fp, fs, tr, groups[g['id']]):
            a = np.ascontiguousarray(fp[t:t+SIZE, x:x+SIZE])
            b = np.ascontiguousarray(fs[t:t+SIZE, x:x+SIZE])
            identifier = int(old['sample_id'])
            root = output / 'patches' / old['split']
            for sub in ('pwave_target', 'swave_target'):
                (root / sub).mkdir(parents=True, exist_ok=True)
            savemat(root / 'pwave_target' / f'p_data_{identifier}.mat', {'data_p': a}, do_compression=False)
            savemat(root / 'swave_target' / f's_data_{identifier}.mat', {'data_s': b}, do_compression=False)
            ep, es = norm(a)**2, norm(b)**2
            fraction = es / (ep + es)
            total = a + b
            scale = max(float(np.abs(total).max()), 1e-8)
            nrms = max(norm(v) / SIZE / scale for v in (a, b, total))
            assert nrms >= .001
            row = dict(old)
            row.update(source_sample_id=identifier, source_time_start_index=old['time_start_index'],
                       source_trace_start_index=old['trace_start_index'],
                       source_pair_sha256=old['pair_sha256'], source_stratum=old['stratum'],
                       time_start_index=t, trace_start_index=x, pair_sha256=array_hash(a, b),
                       s_signal_power_fraction=fraction, stratum=bucket(fraction),
                       patch_class='p_only' if fraction < 1e-8 else 's_only' if fraction > 1-1e-8 else bucket(fraction),
                       normalized_max_component_rms=nrms, coordinates='p_flattened_time_trace',
                       curve_sha256=info['curve_sha256'], flat_gather=str(folder), sampling_x=1,
                       candidate_time_stride=stride, original_record_support_fraction=support)
            records.append(row)
        write_csv(folder / 'patch_records.csv', records)
        complete = {'gather_id': g['id'], 'split': g['split'], 'domain': g['domain'],
                    'source_sha256': g['source_file_sha256'], 'pairs': len(records),
                    'original_input_relative_l2': input_error, 'linearity_relative_l2': linearity,
                    'original_input_source': 'stored full_wavefield checked against P+S' if input_error is not None else 'P+S, matching the original training loader; no stored mixed field',
                    'roundtrip_relative_l2': roundtrip, 'transform': tr.metadata(),
                    'flattened_onset_span_samples': flat_onset_span, 'flattened_onset_std_samples': flat_onset_std,
                    'flattened_onset_picker': flat_pick,
                    'flat_file_sha256': {name: file_hash(folder / name) for name in ('p_flat.npy', 's_flat.npy', 'input_flat.npy')}}
        dump(folder / 'complete.json', complete)
        dump(output / 'progress.json', {'stage': 'building', 'completed_gathers': i+1, 'total_gathers': len(gathers),
                                       'elapsed_seconds': time.monotonic()-started})
        print(f"build {i+1}/{len(gathers)} {g['id']} pairs={len(records)} onset_std={flat_onset_std:.2f} roundtrip={max(roundtrip.values()):.2e} elapsed={time.monotonic()-started:.1f}s", flush=True)


def verify(source, output):
    gathers, groups = preflight(source, output)
    all_rows, checks, seen = [], [], set()
    max_sum_error = 0.
    started = time.monotonic()
    for i, g in enumerate(gathers):
        folder = output / 'gathers' / g['id']
        check = read(folder / 'complete.json')
        # Older helper versions call every reference a model prediction; these
        # datasets use only synthetic truth, including the post-transform QA.
        curve_info = read(folder / 'curve.json')
        curve_info['picker']['limitation'] = 'First strong coherent P onset from synthetic truth; not a calibrated physical first break. One curve does not flatten all distinct P events.'
        dump(folder / 'curve.json', curve_info)
        check['flattened_onset_picker']['source'] = 'Flattened true synthetic P component; first strong coherent onset'
        check['flattened_onset_picker']['limitation'] = 'Residual onset variability includes waveform interference and edge smoothing; not a separation accuracy metric.'
        dump(folder / 'complete.json', check)
        for name, digest in check['flat_file_sha256'].items():
            assert file_hash(folder / name) == digest
        assert file_hash(g['file']) == g['source_file_sha256']
        p = np.load(folder / 'p_flat.npy', mmap_mode='r')
        s = np.load(folder / 's_flat.npy', mmap_mode='r')
        mixed = np.load(folder / 'input_flat.npy', mmap_mode='r')
        for start in range(0, p.shape[0], 256):
            assert np.isfinite(p[start:start+256]).all() and np.isfinite(s[start:start+256]).all()
            assert np.array_equal(p[start:start+256] + s[start:start+256], mixed[start:start+256])
        with (folder / 'patch_records.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        assert {r['sample_id'] for r in rows} == {r['sample_id'] for r in groups[g['id']]}
        for r in rows:
            root = output / 'patches' / r['split']
            a = loadmat(root / 'pwave_target' / f"p_data_{r['sample_id']}.mat")['data_p']
            b = loadmat(root / 'swave_target' / f"s_data_{r['sample_id']}.mat")['data_s']
            assert a.shape == b.shape == (SIZE, SIZE) and a.dtype == b.dtype == np.float32
            t, x = int(r['time_start_index']), int(r['trace_start_index'])
            assert np.array_equal(a, p[t:t+SIZE, x:x+SIZE])
            assert np.array_equal(b, s[t:t+SIZE, x:x+SIZE])
            digest = array_hash(a, b)
            assert digest == r['pair_sha256'] and digest not in seen, f"Duplicate patch {r['sample_id']}"
            seen.add(digest)
            total = a + b
            scale = max(float(np.abs(total).max()), 1e-8)
            assert max(norm(v) / SIZE / scale for v in (a, b, total)) >= .001
            error = float(np.max(np.abs(total / scale - (a / scale + b / scale))))
            max_sum_error = max(max_sum_error, error)
            assert error < 1e-5
        all_rows.extend(rows)
        checks.append(check)
        print(f"verify {i+1}/{len(gathers)} patches={len(all_rows)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    all_rows.sort(key=lambda r: int(r['sample_id']))
    for split in ('train', 'val', 'test'):
        ids = {r['sample_id'] for r in all_rows if r['split'] == split}
        for prefix, sub in [('p', 'pwave_target'), ('s', 'swave_target')]:
            assert {p.name for p in (output / 'patches' / split / sub).glob('*.mat')} == {f'{prefix}_data_{i}.mat' for i in ids}
    write_csv(output / 'patch_manifest.csv', all_rows)
    dump(output / 'gather_manifest.json', [{**g, 'flattened': c} for g, c in zip(gathers, checks)])
    for split in ('val', 'test'):
        write_csv(output / f'historical_unseen_{split}_manifest.csv',
                  [r for r in all_rows if r['split'] == split and r['original_split'] == split])
    # Preserve current domain probability (DDS overlap 20%); recompute strata
    # from new labels rather than blindly copying stale per-file weights.
    domain_mass = collections.Counter()
    with (source / 'training_sampler_weights.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            domain_mass[r['domain']] += float(r['weight'])
    counts = collections.Counter((r['domain'], r['stratum']) for r in all_rows if r['split'] == 'train')
    desired = {'p_dominant': .25, 'mixed': .5, 's_dominant': .25}
    weights = []
    for r in all_rows:
        if r['split'] != 'train':
            continue
        d, b = r['domain'], r['stratum']
        mass = sum(v for k, v in desired.items() if counts[d, k])
        weights.append({'sample_id': r['sample_id'], 'filename': f"p_data_{r['sample_id']}.mat",
                        'domain': d, 'stratum': b, 'weight': domain_mass[d] * desired[b] / mass / counts[d, b]})
    assert abs(sum(r['weight'] for r in weights) - 1.) < 1e-10
    write_csv(output / 'training_sampler_weights.csv', weights)
    summary = {'status': 'passed', 'gathers': len(gathers), 'all_pairs_read_back': len(all_rows),
               'unique_pair_hashes': len(seen), 'split_counts': dict(collections.Counter(r['split'] for r in all_rows)),
               'domain_counts': {split: dict(collections.Counter(r['domain'] for r in all_rows if r['split'] == split))
                                 for split in ('train', 'val', 'test')},
               'stratum_counts': {split: dict(collections.Counter(r['stratum'] for r in all_rows if r['split'] == split))
                                  for split in ('train', 'val', 'test')},
               'all_source_gather_hashes_unchanged': True, 'same_gather_quotas_and_sample_ids': True,
               'all_labels_exact_crops_of_flattened_truth': True, 'all_full_inputs_exact_p_plus_s': True,
               'all_patches_pass_training_weak_filter': True, 'parent_and_profile_split_overlap': False,
               'reserved_content_used': False, 'reservation_sha256': file_hash(REGISTRY),
               'max_linearity_relative_l2': max(c['linearity_relative_l2'] for c in checks),
               'max_roundtrip_relative_l2': max(max(c['roundtrip_relative_l2'].values()) for c in checks),
               'max_normalized_sum_absolute_error': max_sum_error,
               'flattened_onset_std_samples_percentiles': np.percentile([c['flattened_onset_std_samples'] for c in checks], [0,50,90,100]).tolist(),
               'sampling_domain_mass': dict(domain_mass), 'sampling_x': 1, 'training_started': False,
               'source_stratum_retained_count': sum(r['stratum'] == r['source_stratum'] for r in all_rows)}
    dump(output / 'data_verification.json', summary)
    dump(output / 'dataset_summary.json', summary)
    print('VERIFIED ' + json.dumps(summary, ensure_ascii=False), flush=True)


def check_loader(output):
    sys.path.insert(0, str(PROJECT))
    import torch
    from rsnet.data.dataset_ps import DataLoaderTrainPS, DataLoaderValPS
    from rsnet.data.normalize_wrapper import NormalizedDataset
    from rsnet.data.weighted_ps_sampling import make_weighted_sampler
    torch.set_num_threads(2)
    summary = read(output / 'data_verification.json')
    checked, max_error = {}, 0.
    for split in ('train', 'val', 'test'):
        root = str(output / 'patches' / split)
        raw = (DataLoaderTrainPS(root, {'patch_size': 256, 'augment': False}, s_polarity=1)
               if split == 'train' else DataLoaderValPS(root, s_polarity=1))
        dataset = NormalizedDataset(raw)
        assert len(dataset) == summary['split_counts'][split]
        indices = np.unique(np.linspace(0, len(dataset)-1, 32, dtype=int))
        for index in indices:
            inp, p, s, name = dataset[int(index)]
            assert inp.shape == p.shape == s.shape == (1,256,256)
            assert all(torch.isfinite(v).all() for v in (inp,p,s))
            error = float((inp-p-s).abs().max())
            max_error = max(max_error, error)
            assert error < 1e-5
        checked[split] = {'length': len(dataset), 'normalized_samples_checked': len(indices)}
        if split == 'train':
            sampler = make_weighted_sampler(dataset, output / 'training_sampler_weights.csv', seed=42)
            assert len(sampler.weights) == len(dataset) and torch.isfinite(sampler.weights).all()
            assert bool((sampler.weights > 0).all())
            draw = list(sampler)
            assert len(draw) == len(dataset) and min(draw) >= 0 and max(draw) < len(dataset)
            checked['weighted_sampler'] = {'filename_alignment_count': len(sampler.weights), 'draw_count': len(draw)}
    result = {'status': 'passed', 'checks': checked, 'max_normalized_sum_error': max_error}
    dump(output / 'loader_compatibility.json', result)
    return result


def finish(source, output):
    import yaml
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = read(output / 'data_verification.json')
    assert summary['status'] == 'passed'
    loader_check = check_loader(output)
    cfg = yaml.safe_load((PROJECT / 'options' / 'train_ps_rsnet.yml').read_text(encoding='utf-8'))
    cfg['name'] = 'train_ps_rsnet_256_pflatten_20261109'
    cfg['datasets']['train']['rgb_dir'] = str(output / 'patches' / 'train')
    cfg['datasets']['train']['sampling_weights_csv'] = str(output / 'training_sampler_weights.csv')
    cfg['datasets']['train']['img_options'] = {'patch_size': SIZE, 'augment': False}
    for name, split in [('val_datasets', 'val'), ('test_datasets', 'test')]:
        cfg['datasets'][name] = [{**cfg['datasets'][name][0], 'name': f'{split}_ps_pflatten256',
                                  'rgb_dir': str(output / 'patches' / split)}]
    cfg['path'].update(pretrain_network_g=None, resume_state=None, auto_resume=False)
    config_name = 'train_ps_rsnet_256_pflatten.yml'
    config_text = '# P-flattened truth labels; sampling_x=1. New run, no automatic old-checkpoint resume.\n' + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
    (output / config_name).write_text(config_text, encoding='utf-8')
    (PROJECT / 'options' / config_name).write_text(config_text, encoding='utf-8')
    dump(output / 'inference_contract.json', {
        'sampling_x': 1, 'patch_size': 256, 'overlap': 128, 'guard_samples': 64,
        'onset_fraction': .25, 'auto_method': 'arrival',
        'curve_reference_training': 'true P label',
        'curve_reference_real_inference': 'manual P curve or preliminary prediction from an ORIGINAL-coordinate checkpoint',
        'warning': 'A new flattened-coordinate checkpoint should not also bootstrap its own P curve from unflattened input. Supply --p-curve from picks or from the original-coordinate baseline.',
        'restore': 'Inverse each complete padded predicted field, then crop to original nt; never restore cropped patches individually.'})
    preview_dir = output / 'previews'
    preview_dir.mkdir(exist_ok=True)
    gathers = read(source / 'gather_manifest.json')
    domains = sorted({g['domain'] for g in gathers})
    for domain in domains:
        g = next(g for g in gathers if g['domain'] == domain and g['split'] == 'train')
        folder = output / 'gathers' / g['id']
        mat = loadmat(g['file'], variable_names=['data_p', 'data_s'])
        p, s = mat['data_p'], mat['data_s']
        fp, fs = np.load(folder / 'p_flat.npy', mmap_mode='r'), np.load(folder / 's_flat.npy', mmap_mode='r')
        curve = np.load(folder / 'p_curve_samples.npy')
        tr = MoveoutTransform.create(p.shape, curve)
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
        clip = max(float(np.percentile(np.abs(p + s), 99.5)), 1e-8)
        for row, arrays in enumerate([(p+s, p, s), (fp+fs, fp, fs)]):
            for col, a in enumerate(arrays):
                dt = g['dt_s'] * 1000
                axes[row, col].imshow(a, cmap='seismic', vmin=-clip, vmax=clip, aspect='auto',
                    extent=[0, a.shape[1]-1, (a.shape[0]-1)*dt, 0], interpolation='nearest')
                axes[row, col].set_title(('Original' if row == 0 else 'P-flattened') + ' ' + ['P+S input', 'P truth', 'S truth'][col])
                axes[row, col].set_xlabel('Trace index')
                if col == 0:
                    axes[row, col].set_ylabel('Time (ms)' if row == 0 else 'Flattened coordinate (ms)')
                if col < 2:
                    line = curve if row == 0 else np.full_like(curve, curve.max() + tr.guard)
                    axes[row, col].plot(np.arange(len(curve)), line*dt, color='#13b962', linewidth=1)
        fig.suptitle(f'{domain} | {g["id"]} | same shift for input/P/S; original traces retained')
        fig.savefig(preview_dir / f'{domain}_gather.png', dpi=120)
        plt.close(fig)
    with (output / 'patch_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(len(domains), 3, figsize=(10, 2.6 * len(domains)), constrained_layout=True)
    for i, domain in enumerate(domains):
        candidates = [r for r in rows if r['split'] == 'train' and r['domain'] == domain and r['stratum'] == 'mixed']
        r = min(candidates, key=lambda r: abs(float(r['s_signal_power_fraction']) - .5))
        root = output / 'patches/train'
        p = loadmat(root / 'pwave_target' / f"p_data_{r['sample_id']}.mat")['data_p']
        s = loadmat(root / 'swave_target' / f"s_data_{r['sample_id']}.mat")['data_s']
        clip = max(float(np.percentile(np.abs(p+s), 99)), 1e-8)
        for j, a in enumerate((p+s, p, s)):
            axes[i, j].imshow(a, cmap='seismic', vmin=-clip, vmax=clip, aspect='auto')
            axes[i, j].set_title(f'{domain} #{r["sample_id"]} | ' + ['input P+S', 'P label', 'S label'][j])
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    fig.savefig(preview_dir / 'training_patch_examples.png', dpi=120)
    plt.close(fig)
    code_dir = output / 'code'
    code_dir.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), code_dir / Path(__file__).name)
    shutil.copy2(PROJECT / 'rsnet/utils/p_flatten.py', code_dir / 'p_flatten.py')
    readme = f'''# P 波拉平坐标下的 PS 训练集（2026-11-09）

沿用当前 `{source}` 的全部 244 个 gather；没有重新正演、增删母模型或改动原始数据。
训练/验证/测试：13241 / 1400 / 1400 对，共 16041 对 256×256 float32 标签。
原 sample_id、gather 归属、每 gather 数量及集合划分保留；切窗坐标在拉平后重新选择。

## 输入与标签

以每个合成 gather 的真实 P 分量，用与推理相同的 25% 包络首个强相干到时算法提取 p_curve。
三个波场共用 `u=t+max(p_curve)-p_curve[trace]+guard`，guard=64；按需扩展时间轴，使用分数 Fourier 平移。
保存 P_flat、S_flat 和 input_flat=P_flat+S_flat；标签来自真实正演 P/S，不来自 RSNet 预测。
先变换整个 gather 再切 patch。没有添加噪声、独立归一化 P/S、更改相对幅比或逐道随机错动。
磁盘保存原始幅值，现有训练加载器对输入/P/S 共用输入 max-abs 归一化，s_polarity=1。
选择有效能量窗口，排除纯补零和 Fourier 尾迹；每窗至少 50% 位于变换后的原记录范围。
候选时间步长优先32，数量不足才用16/8；道向64并纳入原切窗位置。实际步长逐样本记录。
采样器保持 DDS overlap 20%、其他七类各80%/7，按新 P/S 能量比例重新计算分层权重。

## 文件

- `patches/train|val|test/pwave_target|swave_target`：现有 RSNet 加载器可直接读取。
- `gathers/<id>/p_flat.npy, s_flat.npy, input_flat.npy`：完整拉平波场（含扩展边界）。
- `gathers/<id>/p_curve_samples.npy, moveout.csv, curve.json`：每道到时、平移量及反变换信息。
- `patch_manifest.csv`：新坐标、旧样本来源、内容哈希、真实幅比与有效覆盖比例。
- `data_verification.json`：逐对读回、源文件哈希、精确裁片及完整波场变换核验。
- `previews/`：八类来源的整幅对照与训练 patch 示例。
- `{config_name}`：新训练配置；同名配置已放入项目 options。

## 使用

训练入口：`train.py --config {output / config_name}`。
已使用独立实验名，旧训练配置保留；未启动训练，也未自动恢复旧 checkpoint。
重建：使用项目科学计算环境运行 `build_flattened_dataset.py scan`、`build`、`verify`、`finish`；新目录用 `--output` 指定。
`code/` 保存生成代码与拉平算子快照；完整运行脚本位于项目 `rsnet_ps/scripts/`。

## 推理约定与适用范围

本数据 sampling_x=1，保留原始全部道及道距。与之匹配的推理要使用 `--sampling-x 1`；前次演示的奇偶道模式为2。
实测数据没有真实 P 标签，需人工 P 到时曲线，或先用原坐标训练的旧模型估计 P 曲线，再交给新模型分离。
不要默认让仅在拉平坐标训练的新模型先处理未拉平输入来估计曲线；现有推理支持 `--p-curve` 指定外部曲线。
最后在完整扩展波场上分别反变换 P/S，再裁回原记录时间长度。
一条曲线对齐的是选定的首个强 P 事件，不能保证多个不同倾角的 P 事件同时水平。
训练用真值曲线、实测用估计曲线会有误差差异；数据核验不代表已验证实测分离精度。
继承原数据的局部分层射线物理近似及历史模型暴露范围；新划分母模型互斥，但旧 checkpoint 的历史泛化仍需独立评价。

核验：全量 {summary['all_pairs_read_back']} 对读回通过；最大正反变换相对 L2 误差 {summary['max_roundtrip_relative_l2']:.3g}；
最大线性加和相对 L2 误差 {summary['max_linearity_relative_l2']:.3g}。原始 gather 内容哈希全部未变。
'''
    (output / 'README.md').write_text(readme, encoding='utf-8')
    dump(output / 'COMPLETE.json', {**summary, 'config': str(output / config_name),
                                   'previews': str(preview_dir), 'generation_complete': True,
                                   'loader_compatibility': loader_check})
    print('COMPLETE ' + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['scan', 'build', 'verify', 'finish'])
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    {'scan': scan, 'build': build, 'verify': verify, 'finish': finish}[args.stage](args.source, args.output)


if __name__ == '__main__':
    main()
