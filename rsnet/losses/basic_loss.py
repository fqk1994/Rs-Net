import torch
from torch import nn as nn
from torch.nn import functional as F

from rsnet.archs.vgg_arch import VGGFeatureExtractor
from rsnet.utils.registry import LOSS_REGISTRY
from .loss_util import weighted_loss
import lpips

_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')


@weighted_loss
def charbonnier_loss(pred, target, eps=1e-12):
    return torch.sqrt((pred - target)**2 + eps)


@LOSS_REGISTRY.register()
class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class MSELoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MSELoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * mse_loss(pred, target, weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class CharbonnierLoss(nn.Module):
    """Charbonnier loss (one variant of Robust L1Loss, a differentiable
    variant of L1Loss).

    Described in "Deep Laplacian Pyramid Networks for Fast and Accurate
        Super-Resolution".

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
        eps (float): A value used to control the curvature near zero. Default: 1e-12.
    """

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-12):
        super(CharbonnierLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * charbonnier_loss(pred, target, weight, eps=self.eps, reduction=self.reduction)


@LOSS_REGISTRY.register()
class WeightedTVLoss(L1Loss):
    """Weighted TV loss.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        if reduction not in ['mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: mean | sum')
        super(WeightedTVLoss, self).__init__(loss_weight=loss_weight, reduction=reduction)

    def forward(self, pred, weight=None):
        if weight is None:
            y_weight = None
            x_weight = None
        else:
            y_weight = weight[:, :, :-1, :]
            x_weight = weight[:, :, :, :-1]

        y_diff = super().forward(pred[:, :, :-1, :], pred[:, :, 1:, :], weight=y_weight)
        x_diff = super().forward(pred[:, :, :, :-1], pred[:, :, :, 1:], weight=x_weight)

        loss = x_diff + y_diff

        return loss



@LOSS_REGISTRY.register()
class FKLoss(nn.Module):
    def __init__(self, loss_weight=1.0, criterion='l1', log_scale=False,
                 use_taper=True, phase=False, eps=1e-8):
        super().__init__()
        self.loss_weight = loss_weight
        self.log_scale = log_scale
        self.use_taper = use_taper
        self.phase = phase
        self.eps = eps
        if criterion == 'l1':
            self.criterion = F.l1_loss
        elif criterion == 'mse':
            self.criterion = F.mse_loss
        else:
            raise ValueError(f"FKLoss criterion must be 'l1' or 'mse', got '{criterion}'")

    def _taper(self, T, X, device, dtype):
        wt = torch.hann_window(T, periodic=False, device=device, dtype=dtype)
        wx = torch.hann_window(X, periodic=False, device=device, dtype=dtype)
        return torch.outer(wt, wx)

    def forward(self, pred, target, **kwargs):
        if self.use_taper:
            T, X = pred.shape[-2:]
            taper = self._taper(T, X, pred.device, pred.dtype)
            pred, target = pred * taper, target * taper

        pred_fk = torch.fft.rfft2(pred, dim=(-2, -1), norm='ortho')
        target_fk = torch.fft.rfft2(target, dim=(-2, -1), norm='ortho')

        if self.phase:  # 复数差,保留相位
            diff = pred_fk - target_fk
            return self.loss_weight * (
                self.criterion(diff.real, torch.zeros_like(diff.real)) +
                self.criterion(diff.imag, torch.zeros_like(diff.imag)))

        pred_amp, target_amp = pred_fk.abs(), target_fk.abs()
        if self.log_scale:
            pred_amp = torch.log(pred_amp + self.eps)
            target_amp = torch.log(target_amp + self.eps)
        return self.loss_weight * self.criterion(pred_amp, target_amp)


@LOSS_REGISTRY.register()
class NormalizedMSELoss(nn.Module):
    def __init__(self, loss_weight=1.0, eps=1e-6, reduce_dims=(-1, -2)):
        super().__init__()
        self.loss_weight = loss_weight
        self.eps = eps
        self.reduce_dims = tuple(reduce_dims)

    def forward(self, pred, target, **kwargs):              # ← 用下面这三行替换旧 forward 的内容
        num = ((pred - target) ** 2).sum(dim=self.reduce_dims)   # (N, C)
        den = (target ** 2).sum(dim=self.reduce_dims)            # (N, C)
        return self.loss_weight * num.sum() / (den.sum() + self.eps)
    # def forward(self, pred, target, **kwargs):
    #     num = ((pred - target) ** 2).mean(dim=self.reduce_dims)
    #     den = (target ** 2).mean(dim=self.reduce_dims)
    #     mask = den > self.eps  # 只对有有效能量的patch计算NMSE
    #     if mask.any():
    #         ratio = num[mask] / (den[mask] + self.eps)
    #         return self.loss_weight * ratio.mean()
    #     else:
    #         return pred.new_tensor(0.0)

@LOSS_REGISTRY.register()
class LPIPSLoss(nn.Module):
    """LPIPS perceptual loss.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
        net (str): Backbone, 'alex' | 'vgg' | 'squeeze'. Default: 'alex'.
        in_channels (int): 输入通道数. 1 时会自动 repeat 成 3 通道. Default: 1.
        input_range (tuple): 输入数据的实际范围 (min, max). LPIPS 要求 [-1, 1],
            会自动做线性映射. Default: (-1, 1) 表示已经在 [-1, 1] 不做转换.
            常见: (0, 1) -> 会被映射到 [-1, 1].
        normalize_per_sample (bool): 若数据动态范围跨样本差异大 (如波场),
            可设 True, 每个样本按自身 max(|x|) 归一化到 [-1, 1] 后再喂 LPIPS.
            Default: False.
    """

    def __init__(self,
                 loss_weight=1.0,
                 net='alex',
                 in_channels=1,
                 input_range=(-1, 1),
                 normalize_per_sample=False):
        super().__init__()
        self.loss_weight = loss_weight
        self.in_channels = in_channels
        self.input_range = input_range
        self.normalize_per_sample = normalize_per_sample

        # spatial=False -> 返回标量; lpips=True -> 用线性层加权 (标准 LPIPS)
        self.lpips_net = lpips.LPIPS(net=net, spatial=False, lpips=True)
        # 不训练 LPIPS 自身参数
        for p in self.lpips_net.parameters():
            p.requires_grad = False
        self.lpips_net.eval()

    def _to_lpips_input(self, x):
        # 1) 通道适配
        if self.in_channels == 1:
            x = x.repeat(1, 3, 1, 1)
        elif self.in_channels == 3:
            pass
        else:
            raise ValueError(f"LPIPS only supports 1 or 3 input channels, got {self.in_channels}")

        # 2) 范围适配 -> [-1, 1]
        if self.normalize_per_sample:
            # 按每个样本的 max(|x|) 归一化, 适合 wavefield
            scale = x.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
            x = x / scale
        else:
            lo, hi = self.input_range
            if (lo, hi) != (-1, 1):
                x = (x - lo) / (hi - lo) * 2.0 - 1.0
        return x

    def forward(self, pred, target, **kwargs):
        # LPIPS 内部含 BatchNorm/常数, 用 eval 模式更稳
        pred_in = self._to_lpips_input(pred)
        target_in = self._to_lpips_input(target.detach())  # GT 不回传梯度
        loss = self.lpips_net(pred_in, target_in).mean()
        return self.loss_weight * loss

    def train(self, mode=True):
        # 始终保持 LPIPS 网络 eval, 防止 DDP / 自定义 train() 把它切回 train
        super().train(mode)
        self.lpips_net.eval()
        return self

@LOSS_REGISTRY.register()
class PerceptualLoss(nn.Module):
    """Perceptual loss with commonly used style loss.

    Args:
        layer_weights (dict): The weight for each layer of vgg feature.
            Here is an example: {'conv5_4': 1.}, which means the conv5_4
            feature layer (before relu5_4) will be extracted with weight
            1.0 in calculating losses.
        vgg_type (str): The type of vgg network used as feature extractor.
            Default: 'vgg19'.
        use_input_norm (bool):  If True, normalize the input image in vgg.
            Default: True.
        range_norm (bool): If True, norm images with range [-1, 1] to [0, 1].
            Default: False.
        perceptual_weight (float): If `perceptual_weight > 0`, the perceptual
            loss will be calculated and the loss will multiplied by the
            weight. Default: 1.0.
        style_weight (float): If `style_weight > 0`, the style loss will be
            calculated and the loss will multiplied by the weight.
            Default: 0.
        criterion (str): Criterion used for perceptual loss. Default: 'l1'.
    """

    def __init__(self,
                 layer_weights,
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=False,
                 perceptual_weight=1.0,
                 style_weight=0.,
                 criterion='l1'):
        super(PerceptualLoss, self).__init__()
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.layer_weights = layer_weights
        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm)

        self.criterion_type = criterion
        if self.criterion_type == 'l1':
            self.criterion = torch.nn.L1Loss()
        elif self.criterion_type == 'l2':
            self.criterion = torch.nn.MSELoss()
        elif self.criterion_type == 'fro':
            self.criterion = None
        else:
            raise NotImplementedError(f'{criterion} criterion has not been supported.')

    def forward(self, x, gt):
        """Forward function.

        Args:
            x (Tensor): Input tensor with shape (n, c, h, w).
            gt (Tensor): Ground-truth tensor with shape (n, c, h, w).

        Returns:
            Tensor: Forward results.
        """
        # extract vgg features
        x_features = self.vgg(x)
        gt_features = self.vgg(gt.detach())

        # calculate perceptual loss
        if self.perceptual_weight > 0:
            percep_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    percep_loss += torch.norm(x_features[k] - gt_features[k], p='fro') * self.layer_weights[k]
                else:
                    percep_loss += self.criterion(x_features[k], gt_features[k]) * self.layer_weights[k]
            percep_loss *= self.perceptual_weight
        else:
            percep_loss = None

        # calculate style loss
        if self.style_weight > 0:
            style_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    style_loss += torch.norm(
                        self._gram_mat(x_features[k]) - self._gram_mat(gt_features[k]), p='fro') * self.layer_weights[k]
                else:
                    style_loss += self.criterion(self._gram_mat(x_features[k]), self._gram_mat(
                        gt_features[k])) * self.layer_weights[k]
            style_loss *= self.style_weight
        else:
            style_loss = None

        return percep_loss, style_loss

    def _gram_mat(self, x):
        """Calculate Gram matrix.

        Args:
            x (torch.Tensor): Tensor with shape of (n, c, h, w).

        Returns:
            torch.Tensor: Gram matrix.
        """
        n, c, h, w = x.size()
        features = x.view(n, c, w * h)
        features_t = features.transpose(1, 2)
        gram = features.bmm(features_t) / (c * h * w)
        return gram
