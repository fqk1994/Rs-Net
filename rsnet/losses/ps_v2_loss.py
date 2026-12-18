"""Amplitude-preserving pixel weights and paired 3-sigma masking for LPIPS."""
import math
import torch
from torch import nn
from rsnet.losses.basic_loss import LPIPSLoss


class InverseAmplitudePixelLoss(nn.Module):
    """Downweight larger GT amplitudes without inverse-amplitude singularities.

    u=|target|/max|target|; raw_w=1-alpha*u**power; w=raw_w/mean(raw_w).
    Weights are detached and shared scale normalization keeps mean weight 1.
    Neither targets nor predictions are rescaled or z-scored.
    """
    def __init__(self, kind='l1_mse', alpha=0.5, power=0.5, eps=1e-8):
        super().__init__()
        if kind not in ('l1', 'mse', 'l1_mse'):
            raise ValueError('Pixel loss kind must be l1, mse or l1_mse.')
        if not 0 <= alpha < 1 or not math.isfinite(power) or power <= 0:
            raise ValueError('Require 0 <= alpha < 1 and finite power > 0.')
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError('eps must be finite and positive.')
        self.kind, self.alpha, self.power, self.eps = kind, alpha, power, eps

    def weights(self, target):
        with torch.no_grad():
            amplitude = target.detach().abs().float()
            peak = amplitude.amax(dim=(-2, -1), keepdim=True).clamp_min(self.eps)
            relative = (amplitude / peak).clamp(0, 1)
            raw = 1 - self.alpha * relative.pow(self.power)
            return raw / raw.mean(dim=(-2, -1), keepdim=True)

    def forward(self, prediction, target):
        difference = prediction.float() - target.detach().float()
        if self.kind == 'l1_mse':
            error = difference.abs() + difference.square()
        else:
            error = difference.abs() if self.kind == 'l1' else difference.square()
        return (self.weights(target) * error).mean()


class FKAmplitudeLoss(nn.Module):
    """L1 of full signed-k FFT amplitudes, with shared physical amplitude scale.

    Both temporal frequency signs are included, giving equal treatment to all
    spatial frequencies for odd/even shapes. No per-field peak normalization or
    log-epsilon amplification of weak bins. Pixel losses retain phase/polarity.
    """
    def __init__(self, use_taper=True):
        super().__init__()
        if not isinstance(use_taper, bool):
            raise ValueError('use_taper must be a boolean.')
        self.use_taper = use_taper

    def amplitude_spectrum(self, field):
        if field.ndim != 4 or min(field.shape[-2:]) < 3:
            raise ValueError('FK loss expects (B,C,time,trace) with spatial sizes >= 3.')
        # FFT uses float32 even when the surrounding training uses autocast.
        with torch.autocast(device_type=field.device.type, enabled=False):
            values = field.float()
            if self.use_taper:
                h, w = values.shape[-2:]
                wt = torch.hann_window(h, periodic=False, device=values.device)
                wx = torch.hann_window(w, periodic=False, device=values.device)
                values = values * wt[:, None] * wx[None, :]
            return torch.fft.fft2(values, dim=(-2, -1), norm='ortho').abs()

    def forward(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError('FK prediction and target shapes must match.')
        return (self.amplitude_spectrum(prediction) -
                self.amplitude_spectrum(target.detach())).abs().mean()


def sigma_inlier_mask(field, sigma=3.0):
    """One mask per sample/channel over H,W; constant fields keep all points."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be finite and positive.')
    with torch.no_grad():
        values = field.detach().double()
        mean = values.mean(dim=(-2, -1), keepdim=True)
        deviation = values - mean
        std = deviation.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        return (deviation.abs() <= sigma * std) | (std == 0)


class MaskedLPIPSLoss(LPIPSLoss):
    """Remove outlier locations from both fields before computing LPIPS.

    Default masks are determined by the target, so a prediction cannot hide its
    errors by manufacturing outliers. `union` additionally masks prediction
    outliers. Shared zero filling keeps spatial positions and physical units.
    """
    def __init__(self, sigma=3.0, mask_source='target', **kwargs):
        super().__init__(**kwargs)
        if mask_source not in ('target', 'union'):
            raise ValueError('mask_source must be target or union.')
        if self.normalize_per_sample:
            raise ValueError('Independent LPIPS amplitude normalization is disabled in v2.')
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError('sigma must be finite and positive.')
        self.sigma, self.mask_source = sigma, mask_source

    def prepare_pair(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError('Prediction and target shapes must match.')
        mask = sigma_inlier_mask(target, self.sigma)
        if self.mask_source == 'union':
            mask = mask & sigma_inlier_mask(prediction, self.sigma)
        # torch.where avoids NaN propagation from multiply-by-zero.
        return (torch.where(mask, prediction.float(), 0.),
                torch.where(mask, target.detach().float(), 0.), mask)

    def forward(self, prediction, target, **kwargs):
        pred_clean, target_clean, _ = self.prepare_pair(prediction, target)
        return super().forward(pred_clean, target_clean)
