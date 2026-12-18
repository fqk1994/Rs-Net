# --------------------------------------------------------
# UNetBackbone: 把你训好的 U-Net 编码器包装成多尺度 backbone
# 用来替换 RSNet 里原本的 FocalNet (self.baseball)
#
# 原 FocalNet 的特征分辨率: stem/c0=1/4, c1=1/8, c2=1/16, c3=1/32
# 本 UNet 编码器自然分辨率: stem/c0=1/1, c1=1/2,  c2=1/4,  c3=1/8
#
# 为了让 RSNet 的 decoder 输出尺寸跟 x_in 对齐, 这里额外用 2 次 avgpool
# 把输出整体降两级 -> c0=1/4, c1=1/8, c2=1/16, c3=1/32, 完全匹配 FocalNet
#
# 注意: 所有 Conv2d 都 bias=False, 匹配 model_03.pth 的保存格式
# --------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=5, padding=2, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=5, padding=2, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNetBackbone(nn.Module):
    def __init__(self, in_channels=1, extra_downscale=4):
        """
        Args:
            in_channels: 输入通道数 (地震数据通常 1)
            extra_downscale: 在 backbone 输出之前额外做多少倍下采样,
                             用来对齐 FocalNet 的分辨率 (默认 4).
                             如果训练时报 shape mismatch, 可以改成 2 或 8.
        """
        super().__init__()
        self.extra_downscale = extra_downscale

        self.input = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, padding=2, bias=False),
            nn.ReLU(inplace=True),
        )

        self.down1 = DoubleConv(32, 64)
        self.down2 = DoubleConv(64, 128)
        self.down3 = DoubleConv(128, 256)
        self.down4 = DoubleConv(256, 512)

        self.down64  = nn.Conv2d(64,  64,  kernel_size=2, stride=2, bias=False)
        self.down128 = nn.Conv2d(128, 128, kernel_size=2, stride=2, bias=False)
        self.down256 = nn.Conv2d(256, 256, kernel_size=2, stride=2, bias=False)
        self.down512 = nn.Conv2d(512, 512, kernel_size=2, stride=2, bias=False)

    def _shrink(self, x):
        """用 avg_pool 把 x 的 H/W 再缩小 extra_downscale 倍."""
        if self.extra_downscale <= 1:
            return x
        return F.avg_pool2d(x, kernel_size=self.extra_downscale,
                            stride=self.extra_downscale)

    def forward(self, x):
        stem = self.input(x)          # (B,  32, H,   W)
        c0   = self.down1(stem)       # (B,  64, H,   W)

        x1 = self.down64(c0)          # (B,  64, H/2, W/2)
        c1 = self.down2(x1)           # (B, 128, H/2, W/2)

        x2 = self.down128(c1)         # (B, 128, H/4, W/4)
        c2 = self.down3(x2)           # (B, 256, H/4, W/4)

        x3 = self.down256(c2)         # (B, 256, H/8, W/8)
        c3 = self.down4(x3)           # (B, 512, H/8, W/8)

        # 统一下采样 extra_downscale 倍, 把所有尺度再降一级,
        # 使得 c0 到 x_in 之间的比例跟原 FocalNet 一致.
        stem = self._shrink(stem)     # H   -> H/D
        c0   = self._shrink(c0)       # H   -> H/D
        c1   = self._shrink(c1)       # H/2 -> H/(2D)
        c2   = self._shrink(c2)       # H/4 -> H/(4D)
        c3   = self._shrink(c3)       # H/8 -> H/(8D)

        return (c0, c1, c2, c3), stem