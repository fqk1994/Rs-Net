"""
地震数据归一化方案 + 数据加载的最小修改

核心思想:
  1) 按 patch/sample 做归一化, 不是全局
  2) 用 input 的 max_abs 做参考, 让 target_up 和 target_down 用同一个 scale
     ---> 这样 target_up + target_down = input 这条物理约束仍然成立
  3) 归一化后数据在 [-1, 1] 量级, 适配网络默认初始化

用法: 把 normalize_sample 集成进 data_rgb.py 里, 或者在 DataLoader 的 collate 里加一步。
"""
import torch
import numpy as np
import json, os


def normalize_sample_numpy(inp, up, down, eps=1e-8):
    """
    对 numpy 数组做归一化 (用 input 的 max_abs 作为统一 scale)

    参数:
        inp, up, down: shape (C, H, W) 或 (H, W) 的 numpy 数组
    返回:
        inp_n, up_n, down_n, scale
    """
    scale = float(np.max(np.abs(inp))) + eps
    return inp / scale, up / scale, down / scale, scale


def normalize_sample_torch(inp, up, down, eps=1e-8):
    """
    对 torch 张量做归一化 (按每个样本独立归一化, 支持 batch)

    参数:
        inp, up, down: shape (B, C, H, W) 的 tensor
    返回:
        inp_n, up_n, down_n, scale  (scale shape=(B,1,1,1))
    """
    dims = tuple(range(1, inp.dim()))
    scale = inp.abs().amax(dim=dims, keepdim=True) + eps  # (B,1,1,1)
    return inp / scale, up / scale, down / scale, scale


# ---------------------------------------------------------------
# 数据集包装: 不动原 data_rgb.py 代码, 用 wrapper 加归一化
# ---------------------------------------------------------------
class NormalizedDataset(torch.utils.data.Dataset):

    def __init__(self, base_dataset, return_scale=False):
        self.base = base_dataset
        self.return_scale = return_scale

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):

        item = self.base[idx]

        # 解析返回格式 (兼容 dict / tuple)
        if isinstance(item, dict):
            inp = item['input']; up = item['target_up']; dn = item['target_down']
            fn  = item.get('filename', '')
        else:
            inp, up, dn = item[0], item[1], item[2]
            fn = item[3] if len(item) > 3 else ''

        # 转 tensor (如果不是的话)
        def _to_t(x):
            if isinstance(x, np.ndarray):
                return torch.from_numpy(x).float()
            return x.float()
        inp = _to_t(inp); up = _to_t(up); dn = _to_t(dn)

        if not torch.isfinite(inp).all():
            print(f"[坏文件] idx={idx} fn={fn} "
                  f"Inf={torch.isinf(inp).sum().item()} NaN={torch.isnan(inp).sum().item()}")

        # 归一化 (用 input 的 max_abs)
        scale = inp.abs().max().clamp(min=1e-8)
        inp = inp / scale
        up  = up  / scale
        dn  = dn  / scale

        if self.return_scale:
            return inp, up, dn, fn, scale
        return inp, up, dn, fn


# ---------------------------------------------------------------
# 在 LightningDataModule 里的集成 (替换 train_fqk.py 里的 setup)
# ---------------------------------------------------------------
def patched_setup_example():
    """
    把 train_fqk.py 里 WavefieldSeparationDataModule.setup 的这段:

        self.train_dataset = get_training_data(
            train_cfg['rgb_dir'],
            train_cfg.get('img_options', None),
        )

    换成:

        from rsnet.data.normalize_wrapper import NormalizedDataset

        base_train = get_training_data(
            train_cfg['rgb_dir'],
            train_cfg.get('img_options', None),
        )
        self.train_dataset = NormalizedDataset(base_train)

        base_val_list = [get_validation_data(v['rgb_dir'])
                         for v in ds_cfg['val_datasets']]
        self.val_datasets = [NormalizedDataset(ds) for ds in base_val_list]
    """
    pass
