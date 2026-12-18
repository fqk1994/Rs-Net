#!/usr/bin/env python
"""PS 波分离 —— 实际地震 SGY 数据推理脚本。

模型输出结构 (HRNet v2 / 兼容旧 RSNet):
    tuple(len=2)
      [0] list(len=0)            <- 辅助输出, 推理时用不到
      [1] list                  <- v2 一个最终输出；旧 RSNet 可有多个输出
          Tensor(B,2,H,W)       <- 2 通道 = (P, S) 拼在一起

默认取最后一个 subnet 作为最终输出, 通道 0 = P 波, 通道 1 = S 波。
训练 MAT 按 (时间, 道) 排列；SGY 读写按 (道, 时间) 排列，推理前后转换轴顺序。

用法::

    python -m rsnet.tools.inference_ps_sgy \
        --config options/train_ps_rsnet.yml \
        --ckpt experiments/train_ps_rsnet_12000_nofk/checkpoints/last.ckpt \
        --input_sgy path/to/input.sgy \
        --output_dir path/to/out --patch_size 128 --overlap 32
"""
import os
import copy
import argparse
import json
from pathlib import Path
import time
import yaml
import numpy as np
import torch
import segyio
from tqdm import tqdm

from rsnet.models import build_model


def build_parser():
    p = argparse.ArgumentParser(description='SEG-Y P/S separation with overlapping Hann-blended patches.')
    p.add_argument('--config', type=str, default=str(Path(__file__).resolve().parents[2]/'options/train_ps_rsnet.yml'))
    p.add_argument('--ckpt', type=str, default=None, help='默认加载当前配置实验的 checkpoints/last.ckpt')
    p.add_argument('--input_sgy', '--input-sgy', type=str, required=True)
    p.add_argument('--output_dir', '--output-dir', type=str, default=str(Path(__file__).resolve().parents[2]/'inference_results'))
    p.add_argument('--patch_size', '--patch-size', type=int, default=1024,
                   help='输入 patch 大小, 默认采用配置中的训练 patch_size')
    p.add_argument('--overlap',    type=int, default=512,
                   help='相邻 patch 重叠像素数, 默认 patch_size 的 1/4')
    p.add_argument('--batch_size', '--batch-size', type=int, default=4,
                   help='每批分块数量，默认 4；显存不足可改为 1')
    p.add_argument('--model_axes', choices=('time_trace', 'trace_time'), default='time_trace',
                   help='训练 MAT 的轴顺序；默认 time_trace，trace_time 仅用于对应训练数据或旧结果复现')
    p.add_argument('--device',     type=str, default='auto', help='auto / cuda / cpu / cuda:0')
    p.add_argument('--subnet_idx', type=int, default=-1,
                   help='用哪个 subnet 作为最终输出, 默认 -1 = 最后一个')
    p.add_argument('--p_channel', type=int, default=0, help='P 波在哪个通道, 默认 0')
    p.add_argument('--s_channel', type=int, default=1, help='S 波在哪个通道, 默认 1')
    p.add_argument('--suffix', type=str, default='ps',
                   help='输出文件名后缀, 便于区分不同实验')
    p.add_argument('--save_all_subnets', action='store_true',
                   help='保存每个 subnet 的输出, 方便对比中间监督效果')
    p.add_argument('--debug_once', action='store_true',
                   help='只 forward 第一批 patch 并打印输出结构后退出')
    p.add_argument('--no_ema', action='store_true', help='Use online weights instead of checkpoint EMA weights')
    return p


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def load_inference_weights(model, checkpoint, use_ema=True):
    state = checkpoint.get('state_dict', checkpoint)
    if not hasattr(model, 'net_g'):
        model.load_state_dict(state, strict=True)
        return 'online'
    ema = {key.removeprefix('ema_model.'): value for key, value in state.items()
           if key.startswith('ema_model.')}
    if use_ema and (ema or 'model_ema' in checkpoint):
        model.net_g.load_state_dict(ema or checkpoint['model_ema'], strict=True)
        return 'EMA'
    online = {key.removeprefix('net_g.'): value for key, value in state.items()
              if key.startswith('net_g.')}
    model.net_g.load_state_dict(online or state, strict=True)
    return 'online'


# ------------------ SGY I/O ------------------
def read_sgy(path):
    """返回 (道, 时间) 数组，保留 SGY 的磁盘轴顺序。"""
    with segyio.open(path, 'r', ignore_geometry=True) as f:
        data = np.stack([tr.copy() for tr in f.trace], axis=0)
    return data.astype(np.float32)


def write_sgy(data, src_path, dst_path):
    if Path(src_path).resolve() == Path(dst_path).resolve():
        raise ValueError('Output SGY must not overwrite the source SGY.')
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError('SEG-Y output must be a finite (trace,time) array.')
    with segyio.open(src_path, 'r', ignore_geometry=True) as src:
        if data.shape != (src.tracecount, len(src.samples)):
            raise ValueError('Output trace/sample counts must match the input SEG-Y.')
        spec = segyio.tools.metadata(src)
        with segyio.create(dst_path, spec) as dst:
            for index in range(src.ext_headers + 1):
                dst.text[index] = src.text[index]
            dst.bin = src.bin
            dst.header = src.header
            for i in range(data.shape[0]):
                dst.trace[i] = data[i].astype(np.float32)


# ------------------ helpers ------------------
def hann2d(h, w):
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    return np.clip(np.outer(wy, wx), 1e-3, 1.0)


def describe(obj, prefix=''):
    if isinstance(obj, torch.Tensor):
        return f'{prefix}Tensor(shape={tuple(obj.shape)}, dtype={obj.dtype})'
    if isinstance(obj, (list, tuple)):
        lines = [f'{prefix}{type(obj).__name__}(len={len(obj)})']
        for i, x in enumerate(obj):
            lines.append(describe(x, prefix + f'  [{i}] '))
        return '\n'.join(lines)
    if isinstance(obj, dict):
        lines = [f'{prefix}dict(keys={list(obj.keys())})']
        for k, v in obj.items():
            lines.append(describe(v, prefix + f'  [{k}] '))
        return '\n'.join(lines)
    return f'{prefix}{type(obj).__name__}'


def parse_rsnet_output(out, subnet_idx=-1, p_ch=0, s_ch=1):
    """out = (aux_list, main_list); main_list[subnet_idx] 是 (B, 2, H, W)。

    返回 (p_tensor, s_tensor), 都是 (B, 1, H, W)。
    """
    if not (isinstance(out, tuple) and len(out) == 2):
        raise RuntimeError(f'Expect tuple of (aux, main), got {type(out)}')
    aux_list, main_list = out
    if not isinstance(main_list, list) or len(main_list) == 0:
        raise RuntimeError(f'main_list is empty or not a list: {type(main_list)}')
    if not -len(main_list) <= subnet_idx < len(main_list):
        raise ValueError('Requested output index does not exist in this model.')
    final = main_list[subnet_idx]                    # (B, 2, H, W)
    if final.dim() != 4 or final.shape[1] < 2:
        raise RuntimeError(f'Expect (B,2,H,W), got {tuple(final.shape)}')
    if p_ch == s_ch or min(p_ch, s_ch) < 0 or max(p_ch, s_ch) >= final.shape[1]:
        raise ValueError('P/S channels must be different valid nonnegative channel indices.')
    p_t = final[:, p_ch:p_ch + 1]                    # (B,1,H,W)
    s_t = final[:, s_ch:s_ch + 1]
    return p_t, s_t


def _to_2d_numpy(t):
    a = t.detach().float().squeeze().cpu().numpy()
    if a.ndim == 3:
        a = a[0]
    if a.ndim != 2:
        raise RuntimeError(f'Expect 2D after squeeze, got shape {a.shape}')
    return a


# ------------------ tiling 推理 ------------------
@torch.no_grad()
def tiled_inference(model, volume, patch_size, overlap, device,
                    subnet_idx=-1, p_ch=0, s_ch=1,
                    save_all=False, debug_once=False, batch_size=1):
    """输入和返回值均采用模型训练时的轴顺序，不在分块内部转置。"""
    if patch_size <= 0 or not 0 <= overlap < patch_size:
        raise ValueError('Require patch_size > 0 and 0 <= overlap < patch_size')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 2 or min(volume.shape) < 1 or not np.isfinite(volume).all():
        raise ValueError('Input must be a nonempty finite 2D array.')
    H, W = volume.shape
    stride = patch_size - overlap
    pad_h = (stride - (H - patch_size) % stride) % stride if H > patch_size else patch_size - H
    pad_w = (stride - (W - patch_size) % stride) % stride if W > patch_size else patch_size - W
    padded = np.pad(volume, ((0, pad_h), (0, pad_w)), mode='reflect')
    Hp, Wp = padded.shape

    # 主输出累加器
    p_acc = np.zeros((Hp, Wp), dtype=np.float32)
    s_acc = np.zeros((Hp, Wp), dtype=np.float32)
    weight = np.zeros((Hp, Wp), dtype=np.float32)
    win = hann2d(patch_size, patch_size)

    # 可选: 所有 subnet 的累加器 (第一次 forward 后按 subnet 数量初始化)
    all_accs = None

    ys = list(range(0, Hp - patch_size + 1, stride))
    xs = list(range(0, Wp - patch_size + 1, stride))
    if not ys or ys[-1] + patch_size < Hp:
        ys.append(Hp - patch_size)
    if not xs or xs[-1] + patch_size < Wp:
        xs.append(Wp - patch_size)

    pbar = tqdm(total=len(ys) * len(xs), desc='Tiling inference (P/S)')
    coordinates = [(y,x) for y in ys for x in xs]
    try:
        for start in range(0,len(coordinates),batch_size):
            positions = coordinates[start:start+batch_size]
            patches = np.stack([padded[y:y+patch_size,x:x+patch_size] for y,x in positions])
            # Separate max-abs scale per patch, shared by its P/S outputs.
            scales = np.maximum(np.abs(patches).max(axis=(1,2)),1e-8)
            tensor = torch.from_numpy(patches/scales[:,None,None])[:,None].to(device)
            out = model(tensor)
            if start == 0:
                print('\n===== Model output structure (first patch batch) =====')
                print(describe(out))
                if debug_once:
                    return None,None,None
                if save_all:
                    all_accs = {i:[np.zeros((Hp,Wp),dtype=np.float32),np.zeros((Hp,Wp),dtype=np.float32)]
                                for i in range(len(out[1]))}
            p_t,s_t = parse_rsnet_output(out,subnet_idx,p_ch,s_ch)
            if p_t.shape != (len(positions),1,patch_size,patch_size) or s_t.shape != p_t.shape:
                raise RuntimeError('Model output batch/spatial dimensions must match its input patches.')
            p_np = p_t[:,0].float().cpu().numpy()*scales[:,None,None]
            s_np = s_t[:,0].float().cpu().numpy()*scales[:,None,None]
            if not np.isfinite(p_np).all() or not np.isfinite(s_np).all():
                raise RuntimeError('Model produced nonfinite predictions.')
            for index,(y,x) in enumerate(positions):
                region = np.s_[y:y+patch_size,x:x+patch_size]
                p_acc[region] += p_np[index]*win
                s_acc[region] += s_np[index]*win
                weight[region] += win
            if save_all:
                for i,(pa,sa) in all_accs.items():
                    p_i,s_i = parse_rsnet_output(out,i,p_ch,s_ch)
                    p_values=p_i[:,0].float().cpu().numpy()*scales[:,None,None]
                    s_values=s_i[:,0].float().cpu().numpy()*scales[:,None,None]
                    for index,(y,x) in enumerate(positions):
                        region = np.s_[y:y+patch_size,x:x+patch_size]
                        pa[region] += p_values[index]*win
                        sa[region] += s_values[index]*win
            pbar.update(len(positions))
    finally:
        pbar.close()
    if not np.all(weight > 0):
        raise RuntimeError('Overlap stitching left uncovered samples.')

    p_full = p_acc / weight
    s_full = s_acc / weight

    all_final = None
    if save_all and all_accs is not None:
        all_final = {}
        for i, (pa, sa) in all_accs.items():
            all_final[i] = (pa[:H, :W] / weight[:H, :W],
                            sa[:H, :W] / weight[:H, :W])

    return p_full[:H, :W], s_full[:H, :W], all_final


# ------------------ main ------------------
def load_inference_model(args):
    """Shared frozen checkpoint/EMA loader for ordinary and flattened inference."""
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if args.batch_size < 1:
        raise ValueError('batch_size must be positive')
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(cfg.get('cpu_threads',8))
    if args.ckpt is None:
        experiments = Path(cfg.get('path',{}).get('experiments_root','experiments'))
        if not experiments.is_absolute():
            experiments = Path(__file__).resolve().parents[2]/experiments
        args.ckpt = str(experiments/cfg['name']/'checkpoints/last.ckpt')
    print(f'Checkpoint: {args.ckpt}',flush=True)
    state = torch.load(args.ckpt,map_location='cpu',weights_only=False)
    # Saved architecture and patch settings are authoritative for this model.
    saved_config = state.get('hyper_parameters',{}).get('opt')
    model_config = saved_config if saved_config is not None else cfg

    train_patch_size = model_config.get('datasets', {}).get('train', {}).get('img_options', {}).get('patch_size')
    patch_size = args.patch_size if args.patch_size is not None else train_patch_size
    if patch_size is None:
        raise ValueError('Specify --patch_size or datasets.train.img_options.patch_size')
    overlap = args.overlap if args.overlap is not None else patch_size // 4
    if patch_size <= 0 or not 0 <= overlap < patch_size:
        raise ValueError('Require patch_size > 0 and 0 <= overlap < patch_size')
    if train_patch_size is not None and patch_size != train_patch_size:
        print(f'[warn] inference patch_size={patch_size}, training patch_size={train_patch_size}')

    inference_config = copy.deepcopy(model_config)
    # Projection is an output policy, not a parameter-shape setting. Honor the
    # current RSNet config even when loading an older projected checkpoint.
    if inference_config.get('network_g', {}).get('type') == 'RSNetPS':
        inference_config['network_g']['enforce_conservation'] = cfg.get('network_g', {}).get('enforce_conservation', False)
        print(f"Output conservation projection: {inference_config['network_g']['enforce_conservation']}", flush=True)
    if 'train' in inference_config:
        inference_config['train'].setdefault('ema', {})['enabled'] = False
    model = build_model(inference_config)
    weights = load_inference_weights(model, state, use_ema=not args.no_ema)
    step = state.get('global_step')
    del state
    print(f'Inference weights: {weights}, step={step}, device={args.device}',flush=True)
    model.to(args.device).eval()
    return model, patch_size, overlap, {'checkpoint_step': step, 'weights': weights}


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    model, patch_size, overlap, model_info = load_inference_model(args)
    step, weights = model_info['checkpoint_step'], model_info['weights']

    print(f'Loading SGY: {args.input_sgy}')
    data = read_sgy(args.input_sgy)
    print(f'Data shape: {data.shape}, min={data.min():.3e}, max={data.max():.3e}')
    model_data = np.ascontiguousarray(data.T if args.model_axes == 'time_trace' else data)
    print(f'Model axes: {args.model_axes}, shape: {model_data.shape}, '
          f'patch_size={patch_size}, overlap={overlap}')

    started=time.monotonic()
    p_wave, s_wave, all_sub = tiled_inference(
        model, model_data,
        patch_size=patch_size,
        overlap=overlap,
        device=args.device,
        subnet_idx=args.subnet_idx,
        p_ch=args.p_channel,
        s_ch=args.s_channel,
        save_all=args.save_all_subnets,
        debug_once=args.debug_once,
        batch_size=args.batch_size,
    )
    if p_wave is None:
        print('Debug-only run, exit.')
        return

    if args.model_axes == 'time_trace':
        p_wave, s_wave = p_wave.T, s_wave.T
        if all_sub is not None:
            all_sub = {index: (pred_p.T, pred_s.T) for index, (pred_p, pred_s) in all_sub.items()}

    base = os.path.splitext(os.path.basename(args.input_sgy))[0]
    suffix = '_'+args.suffix if args.suffix else ''
    p_path = os.path.join(args.output_dir, f'{base}_p{suffix}.sgy')
    s_path = os.path.join(args.output_dir, f'{base}_s{suffix}.sgy')
    write_sgy(p_wave, args.input_sgy, p_path)
    write_sgy(s_wave, args.input_sgy, s_path)
    print(f'Saved: {p_path}\n       {s_path}')

    if all_sub is not None:
        for i, (p_i, s_i) in all_sub.items():
            p_i_path = os.path.join(args.output_dir, f'{base}_subnet{i}_p{suffix}.sgy')
            s_i_path = os.path.join(args.output_dir, f'{base}_subnet{i}_s{suffix}.sgy')
            write_sgy(p_i, args.input_sgy, p_i_path)
            write_sgy(s_i, args.input_sgy, s_i_path)
            print(f'Saved: {p_i_path}\n       {s_i_path}')
    stored_p,stored_s=read_sgy(p_path),read_sgy(s_path)
    np.testing.assert_allclose(stored_p,p_wave,rtol=2e-6,atol=1e-10)
    np.testing.assert_allclose(stored_s,s_wave,rtol=2e-6,atol=1e-10)
    residual=(stored_p.astype(np.float64)+stored_s.astype(np.float64)-data)
    relative_error=float(np.linalg.norm(residual.ravel())/max(np.linalg.norm(data.astype(np.float64).ravel()),1e-30))
    report={'input_sgy':str(Path(args.input_sgy).resolve()),'output_p':str(Path(p_path).resolve()),
            'output_s':str(Path(s_path).resolve()),'checkpoint':str(Path(args.ckpt).resolve()),
            'checkpoint_step':step,'weights':weights,'device':args.device,'model_axes':args.model_axes,
            'shape_trace_time':list(data.shape),'patch_size':patch_size,'overlap':overlap,
            'stride':patch_size-overlap,'batch_size':args.batch_size,
            'normalization':'per-patch input max-abs shared by P/S; amplitudes restored before blending',
            'blend':'Hann window, clipped to >=1e-3, divided by accumulated window weights',
            'sgy_roundtrip_verified':True,'persisted_reconstruction_relative_l2':relative_error,
            'persisted_reconstruction_max_abs':float(np.abs(residual).max()),
            'elapsed_seconds':time.monotonic()-started}
    metadata_path=Path(args.output_dir)/f'{base}{suffix}_inference.json'
    metadata_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'P+S relative reconstruction error after SEG-Y write: {relative_error:.3e}')
    print(f'Metadata: {metadata_path}',flush=True)


if __name__ == '__main__':
    main()
