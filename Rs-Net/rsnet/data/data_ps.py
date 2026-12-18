"""PS 波分离数据入口 (对应上下行波分离的 data_rgb.py)。"""
import os
from .dataset_ps import DataLoaderTrainPS, DataLoaderValPS, DataLoaderTestPS


def get_ps_training_data(rgb_dir, img_options=None, s_polarity=1):
    """加载 PS 分离训练集。

    rgb_dir 下需要包含两个子目录：
        target_p/  P 波场 (.mat)
        target_s/  S 波场 (.mat)
    两者文件名一一对应，模型输入 = target_p + target_s。
    s_polarity 为读入 S 标签的符号系数，默认 +1，校正后再合成输入。

    img_options (dict, 可选)：
        patch_size (int): 训练时随机裁剪 patch 大小。不设则不裁剪。
        augment   (bool): 是否做随机翻转 (默认 True)。
    """
    assert os.path.exists(rgb_dir), f"训练目录不存在: {rgb_dir}"
    return DataLoaderTrainPS(rgb_dir, img_options, None, s_polarity=s_polarity)


def get_ps_validation_data(rgb_dir, s_polarity=1):
    """加载 PS 分离验证集。目录结构同训练集 (target_p / target_s)。"""
    assert os.path.exists(rgb_dir), f"验证目录不存在: {rgb_dir}"
    return DataLoaderValPS(rgb_dir, None, s_polarity=s_polarity)


def get_ps_test_data(rgb_dir):
    """加载 PS 分离测试集 (仅输入)。支持 rgb_dir/input、rgb_dir/test 或 rgb_dir 自身。"""
    assert os.path.exists(rgb_dir), f"测试目录不存在: {rgb_dir}"
    return DataLoaderTestPS(rgb_dir, None)
