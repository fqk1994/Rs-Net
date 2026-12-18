import cv2
import numpy as np
import torch
import torch.nn.functional as F
from functools import partial
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

from rsnet.metrics.metric_util import reorder_image, to_y_channel
from rsnet.utils.color_util import rgb2ycbcr_pt
from rsnet.utils.registry import METRIC_REGISTRY


# =============================================================
# 工具：根据真值(img2 / GT)动态计算 data_range
#   - 地震波场是带正负号的浮点数, 没有固定的 [0,255] 范围
#   - 用 GT 的 (max - min) 作为信号峰峰值, 与 skimage 的 data_range 语义一致
#   - 加 eps 防止全零数据除零
# =============================================================
def _auto_data_range(gt, eps=1e-8):
    if isinstance(gt, np.ndarray):
        dr = float(gt.max() - gt.min())
    elif isinstance(gt, torch.Tensor):
        dr = float(gt.max().item() - gt.min().item())
    else:
        dr = 1.0
    return max(dr, eps)


class Bandwise(object):
    def __init__(self, index_fn):
        self.index_fn = index_fn

    def __call__(self, X, Y):
        C = X.shape[-1]
        bwindex = []
        for ch in range(C):
            x = X[..., ch]
            y = Y[..., ch]
            index = self.index_fn(x, y)
            bwindex.append(index)
        return bwindex


# =============================================================
# numpy 版 PSNR
#   - 改动: data_range 不再写死 255, 默认由 GT 动态推断
#   - 也可以在调用处通过 kwargs 传 data_range 显式指定
# =============================================================
@METRIC_REGISTRY.register()
def calculate_psnr(img, img2, **kwargs):
    """
    img:  预测 (H, W, C) 或 (H, W)
    img2: 真值 (H, W, C) 或 (H, W)   <-- data_range 以这个为准
    """
    data_range = kwargs.get('data_range', None)
    if data_range is None:
        data_range = _auto_data_range(img2)
    cal_bwpsnr = Bandwise(partial(compare_psnr, data_range=data_range))
    psnr = np.mean(cal_bwpsnr(img2, img))
    return psnr


# =============================================================
# torch 版 PSNR
#   - 改动: 不再假设 [0,1], MAX 由每个样本的 GT 动态决定
#   - test_y_channel 默认关掉(地震单通道, 没有 YCbCr 概念)
# =============================================================
@METRIC_REGISTRY.register()
def calculate_psnr_pt(img, img2, crop_border, test_y_channel=False, **kwargs):
    """Calculate PSNR (PyTorch version) for seismic / general float data.

    Args:
        img  (Tensor): 预测, shape (n, c, h, w), 任意浮点范围
        img2 (Tensor): 真值, shape (n, c, h, w), 任意浮点范围
        crop_border (int): 裁边像素数
        test_y_channel (bool): 仅 RGB 图像时使用. 地震数据请保持 False.

    Returns:
        Tensor: 形状 (n,), 每个样本的 PSNR (dB).
    """
    assert img.shape == img2.shape, (f'Image shapes are different: {img.shape}, {img2.shape}.')

    if crop_border != 0:
        img = img[:, :, crop_border:-crop_border, crop_border:-crop_border]
        img2 = img2[:, :, crop_border:-crop_border, crop_border:-crop_border]

    if test_y_channel and img.shape[1] == 3:
        img = rgb2ycbcr_pt(img, y_only=True)
        img2 = rgb2ycbcr_pt(img2, y_only=True)

    img = img.to(torch.float64)
    img2 = img2.to(torch.float64)

    # 每个样本独立的 data_range = GT 的 max-min (peak-to-peak)
    n = img2.shape[0]
    gt_flat = img2.reshape(n, -1)
    data_range = (gt_flat.max(dim=1).values - gt_flat.min(dim=1).values).clamp(min=1e-8)

    mse = torch.mean((img - img2) ** 2, dim=[1, 2, 3])
    psnr = 10. * torch.log10((data_range ** 2) / (mse + 1e-12))
    return psnr


# =============================================================
# numpy 版 SSIM
#   - 改动: data_range 由 GT 动态推断, 传给 skimage.compare_ssim
#     skimage 内部会用 (0.01*data_range)^2 / (0.03*data_range)^2 做 c1/c2,
#     所以传对 data_range 就同时修好了 SSIM 的常数
# =============================================================
@METRIC_REGISTRY.register()
def calculate_ssim(img, img2, **kwargs):
    data_range = kwargs.get('data_range', None)
    if data_range is None:
        data_range = _auto_data_range(img2)
    cal_bwssim = Bandwise(partial(compare_ssim, data_range=data_range))
    ssim = np.mean(cal_bwssim(img2, img))
    return ssim


# =============================================================
# torch 版 SSIM
#   - 改动: 把图像和常数 c1, c2 都按 GT 的 data_range 缩放
#   - 不再 *255, 不再假设 [0,1]
# =============================================================
@METRIC_REGISTRY.register()
def calculate_ssim_pt(img, img2, crop_border, test_y_channel=False, **kwargs):
    """Calculate SSIM (PyTorch version) for seismic / general float data."""
    assert img.shape == img2.shape, (f'Image shapes are different: {img.shape}, {img2.shape}.')

    if crop_border != 0:
        img = img[:, :, crop_border:-crop_border, crop_border:-crop_border]
        img2 = img2[:, :, crop_border:-crop_border, crop_border:-crop_border]

    if test_y_channel and img.shape[1] == 3:
        img = rgb2ycbcr_pt(img, y_only=True)
        img2 = rgb2ycbcr_pt(img2, y_only=True)

    img = img.to(torch.float64)
    img2 = img2.to(torch.float64)

    # 逐样本动态 data_range
    n = img2.shape[0]
    gt_flat = img2.reshape(n, -1)
    data_range = (gt_flat.max(dim=1).values - gt_flat.min(dim=1).values).clamp(min=1e-8)
    # reshape 成 (n,1,1,1) 便于广播
    dr = data_range.view(n, 1, 1, 1)

    ssim = _ssim_pth(img, img2, data_range=dr)
    return ssim


def _ssim(img, img2, data_range=255.0):
    """numpy 单通道 SSIM, 暴露 data_range 以兼容地震数据."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return ssim_map.mean()


def _ssim_pth(img, img2, data_range=None):
    """PyTorch SSIM.
    data_range:
        - None  -> 退回旧行为 (按 [0,1] -> *255 处理), 仅兼容自然图像
        - float -> 标量 data_range
        - Tensor of shape (n,1,1,1) -> 逐样本 data_range (推荐, 用于地震)
    """
    if data_range is None:
        # 旧行为: 假设输入是 [0,1]
        scale = 255.0
        img = img * scale
        img2 = img2 * scale
        c1 = (0.01 * scale) ** 2
        c2 = (0.03 * scale) ** 2
    else:
        # 新行为: 用真实 data_range, 不缩放图像本身
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2

    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    window = torch.from_numpy(window).view(1, 1, 11, 11) \
                  .expand(img.size(1), 1, 11, 11).to(img.dtype).to(img.device)

    mu1 = F.conv2d(img, window, stride=1, padding=0, groups=img.shape[1])
    mu2 = F.conv2d(img2, window, stride=1, padding=0, groups=img2.shape[1])
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img * img, window, stride=1, padding=0, groups=img.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, stride=1, padding=0, groups=img.shape[1]) - mu2_sq
    sigma12 = F.conv2d(img * img2, window, stride=1, padding=0, groups=img.shape[1]) - mu1_mu2

    cs_map = (2 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    ssim_map = ((2 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)) * cs_map
    return ssim_map.mean([1, 2, 3])