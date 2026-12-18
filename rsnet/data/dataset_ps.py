"""PS 波分离数据集加载器。

与上下行波分离 (dataset_rgb.py) 结构一致，只是把标签语义换成 P 波 / S 波：

    target_up   -> pwave_target
    target_down -> swave_target

P/S 按文件名里的编号显式配对 (p_data_N.mat <-> s_data_N.mat)，不依赖两个目录
排序顺序恰好对齐。通道约定: 通道 0 = P 波, 通道 1 = S 波。
"""
import numpy as np
import os
import re
from torch.utils.data import Dataset
import torch
from rsnet.data.image_utils import is_mat_file, load_mat
import random

# P / S 标签所在的子目录名
P_SUBDIR = 'pwave_target'
S_SUBDIR = 'swave_target'

_NUM_RE = re.compile(r'(\d+)')


def _index_of(name):
    """从文件名里抽出样本编号: p_data_1234.mat -> 1234。

    取最后一个数字串，避免前缀里的数字干扰。
    """
    nums = _NUM_RE.findall(os.path.splitext(os.path.basename(name))[0])
    if not nums:
        raise ValueError(f"文件名里找不到样本编号，无法配对: {name}")
    return int(nums[-1])


def _index_map(d):
    """把一个目录扫成 {编号: 完整路径}。编号重复时直接报错，避免静默取错。"""
    assert os.path.isdir(d), f"目录不存在: {d}"
    out = {}
    for f in sorted(os.listdir(d)):
        if not is_mat_file(f):
            continue
        i = _index_of(f)
        if i in out:
            raise ValueError(
                f"编号 {i} 在 {d} 下出现多次: {os.path.basename(out[i])} / {f}，无法唯一配对")
        out[i] = os.path.join(d, f)
    return out


def _paired_mat_lists(rgb_dir, p_subdir=P_SUBDIR, s_subdir=S_SUBDIR):
    """按文件名编号显式配对 P/S，返回两个等长、逐位对应的路径列表。

    不依赖两个目录的文件名前缀相同（实际是 p_data_N / s_data_N），也不依赖
    sorted 顺序恰好对齐——只有编号在两边都存在的样本才保留。
    """
    p_map = _index_map(os.path.join(rgb_dir, p_subdir))
    s_map = _index_map(os.path.join(rgb_dir, s_subdir))

    common = sorted(p_map.keys() & s_map.keys())
    only_p = sorted(p_map.keys() - s_map.keys())
    only_s = sorted(s_map.keys() - p_map.keys())
    if only_p or only_s:
        print(f"[dataset_ps] {rgb_dir}: 丢弃无法配对的样本 "
              f"(只有 P 的 {len(only_p)} 个, 只有 S 的 {len(only_s)} 个)。"
              f"示例: P-only={only_p[:3]} S-only={only_s[:3]}")

    assert common, f"在 {rgb_dir} 下没有任何可配对的 .mat 样本"
    return [p_map[i] for i in common], [s_map[i] for i in common]


def _load_mat_field(path, candidate_keys=('Data', 'data_p', 'data_s', 'p_data', 's_data')):
    """加载 .mat 文件并自动取出二维波场数据。

    优先按 candidate_keys 顺序尝试，如果都没有，则取第一个非下划线开头的字段。
    """
    mat = load_mat(path)
    for k in candidate_keys:
        if k in mat:
            return mat[k]
    # 退路：找第一个非元数据字段
    for k, v in mat.items():
        if not k.startswith('__') and isinstance(v, np.ndarray):
            return v
    raise KeyError(f"在 {path} 中找不到可用的波场数据字段，已尝试: {candidate_keys}")


def _to_tensor(arr):
    """numpy ndarray -> float32 tensor，并确保形状为 (C, H, W)。

    - 若是 2D (H, W)          → 增加单通道维度 (1, H, W)
    - 若是 3D 且最后一维 ≤4   → 视为 (H, W, C)，permute 到 (C, H, W)
    - 若是 3D 且首维 ≤4       → 视为已经是 (C, H, W)
    """
    arr = np.ascontiguousarray(np.float32(arr))
    t = torch.from_numpy(arr)
    if t.dim() == 2:
        t = t.unsqueeze(0)
    elif t.dim() == 3:
        if t.shape[-1] <= 4 and t.shape[0] > 4:
            t = t.permute(2, 0, 1).contiguous()
        # 否则假定已是 (C, H, W)
    else:
        raise ValueError(f"不支持的张量维度: {tuple(t.shape)}")
    return t


def _validate_s_polarity(s_polarity):
    if isinstance(s_polarity, bool) or s_polarity not in (-1, 1):
        raise ValueError(f's_polarity must be +1 or -1, got {s_polarity!r}')
    return s_polarity


##################################################################################################
class DataLoaderTrainPS(Dataset):
    """PS 分离训练集加载器。

    期望目录结构::

        rgb_dir/
            pwave_target/  p_data_N.mat   # P 波场（监督标签 1）
            swave_target/  s_data_N.mat   # S 波场（监督标签 2）

    两个子目录按文件名里的编号 N 显式配对，不依赖排序顺序恰好对齐。
    s_polarity 只作用于读入的 S 标签，默认 +1 保留历史行为。
    设为 -1 时输入为 P - S_file，返回的 S 标签为 -S_file；磁盘文件不变。
    模型输入始终由校正后的 P + S 相加得到。
    """

    def __init__(self, rgb_dir, img_options=None, target_transform=None, s_polarity=1):
        super(DataLoaderTrainPS, self).__init__()

        self.target_transform = target_transform
        self.img_options = img_options or {}
        self.s_polarity = _validate_s_polarity(s_polarity)

        self.target_p_filenames, self.target_s_filenames = _paired_mat_lists(rgb_dir)
        self.tar_size = len(self.target_p_filenames)

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index = index % self.tar_size

        tgt_p = _to_tensor(_load_mat_field(self.target_p_filenames[tar_index]))
        tgt_s = self.s_polarity * _to_tensor(_load_mat_field(self.target_s_filenames[tar_index]))
        inp = tgt_p + tgt_s

        # 可选: 随机裁剪 patch
        ps = self.img_options.get('patch_size', None)
        if ps is not None and inp.shape[-1] >= ps and inp.shape[-2] >= ps:
            H, W = inp.shape[-2], inp.shape[-1]
            top = random.randint(0, H - ps)
            left = random.randint(0, W - ps)
            inp = inp[..., top:top + ps, left:left + ps]
            tgt_p = tgt_p[..., top:top + ps, left:left + ps]
            tgt_s = tgt_s[..., top:top + ps, left:left + ps]

        # 可选: 随机翻转 (默认开启)
        if self.img_options.get('augment', True):
            if random.random() < 0.5:
                inp = torch.flip(inp, dims=[-1])
                tgt_p = torch.flip(tgt_p, dims=[-1])
                tgt_s = torch.flip(tgt_s, dims=[-1])
            if random.random() < 0.5:
                inp = torch.flip(inp, dims=[-2])
                tgt_p = torch.flip(tgt_p, dims=[-2])
                tgt_s = torch.flip(tgt_s, dims=[-2])

        filename = os.path.split(self.target_p_filenames[tar_index])[-1]
        return inp, tgt_p, tgt_s, filename


##################################################################################################
class DataLoaderValPS(Dataset):
    """PS 分离验证集加载器，s_polarity 应与训练集一致，无数据增强。"""

    def __init__(self, rgb_dir, target_transform=None, s_polarity=1):
        super(DataLoaderValPS, self).__init__()

        self.target_transform = target_transform
        self.s_polarity = _validate_s_polarity(s_polarity)

        self.target_p_filenames, self.target_s_filenames = _paired_mat_lists(rgb_dir)
        self.tar_size = len(self.target_p_filenames)

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index = index % self.tar_size

        tgt_p = _to_tensor(_load_mat_field(self.target_p_filenames[tar_index]))
        tgt_s = self.s_polarity * _to_tensor(_load_mat_field(self.target_s_filenames[tar_index]))
        inp = tgt_p + tgt_s

        filename = os.path.split(self.target_p_filenames[tar_index])[-1]
        return inp, tgt_p, tgt_s, filename


##################################################################################################
class DataLoaderTestPS(Dataset):
    """PS 分离推理加载器：只需要输入总波场 (*.mat)，没有标签。

    兼容三种摆放方式: rgb_dir/input/*.mat、rgb_dir/test/*.mat 或 rgb_dir 自身。
    """

    def __init__(self, rgb_dir, target_transform=None):
        super(DataLoaderTestPS, self).__init__()

        self.target_transform = target_transform

        sub_input = os.path.join(rgb_dir, 'input')
        sub_test = os.path.join(rgb_dir, 'test')
        if os.path.isdir(sub_input):
            self.input_filenames = _list_mat(sub_input)
        elif os.path.isdir(sub_test):
            self.input_filenames = _list_mat(sub_test)
        else:
            self.input_filenames = _list_mat(rgb_dir)

        self.tar_size = len(self.input_filenames)

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index = index % self.tar_size
        inp = _to_tensor(_load_mat_field(self.input_filenames[tar_index]))
        filename = os.path.split(self.input_filenames[tar_index])[-1]
        return inp, filename
