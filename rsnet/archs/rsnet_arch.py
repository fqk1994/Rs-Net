# --------------------------------------------------------
# Reversible Column Networks  ——  地震波场分离专用版本
# 任务：单通道地震波场 -> 上行波 + 下行波 分离
#
# 关键设计：
#   1. in_channels=1，out_channels=1，真正的单通道网络
#   2. FocalNet 第一层 Conv 改为 1 通道输入，直接匹配你的单通道预训练权重
#   3. 不做输入归一化，依赖网络内部 LayerNorm
#   4. prompt 保持 learnable token 模式（你之前同意的）
#   5. 输出 = (上行波, 下行波)，支持两种预测模式：
#        - 'direct'  : 直接预测两路，训练时用守恒损失 |up+down - x_in| 约束
#        - 'residual': 预测上行波，下行波 = x_in - 上行波 (天然守恒)
# --------------------------------------------------------
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
from rsnet.utils.registry import ARCH_REGISTRY
from rsnet.archs.rsnet.classifier import PretrainedConvNext
# from rsnet.archs.rsnet.focalnet import build_focalnet
from rsnet.archs.rsnet.unet_backbone import UNetBackbone
from rsnet.archs.rsnet.modules_sig import ConvNextBlock, Decoder, LayerNorm, NAFBlock, SimDecoder, \
    UpSampleConvnext
from rsnet.archs.rsnet.revcol_function import ReverseFunction
from rsnet.models.model_zoo import prepare_model_path


# ==================== 原网络组件  ====================
class Fusion(nn.Module):
    def __init__(self, level, channels, first_col) -> None:
        super().__init__()
        self.level = level
        self.first_col = first_col
        self.down = nn.Sequential(
            nn.Conv2d(channels[level - 1], channels[level], kernel_size=2, stride=2),
            LayerNorm(channels[level], eps=1e-6, data_format="channels_first"),
        ) if level in [1, 2, 3] else nn.Identity()
        if not first_col:
            self.up = UpSampleConvnext(1, channels[level + 1], channels[level]) if level in [0, 1, 2] else nn.Identity()

    def forward(self, *args):
        c_down, c_up = args
        if self.first_col:
            return self.down(c_down)
        if self.level == 3:
            return self.down(c_down)
        return self.up(c_up) + self.down(c_down)


class Level(nn.Module):
    def __init__(self, level, channels, layers, kernel_size, first_col, dp_rate=0.0, block_type=ConvNextBlock) -> None:
        super().__init__()
        countlayer = sum(layers[:level])
        expansion = 4
        self.fusion = Fusion(level, channels, first_col)
        modules = [block_type(channels[level], expansion * channels[level], channels[level], kernel_size=kernel_size,
                              layer_scale_init_value=1e-6, drop_path=dp_rate[countlayer + i]) for i in
                   range(layers[level])]
        self.blocks = nn.Sequential(*modules)

    def forward(self, *args):
        x = self.fusion(*args)
        return self.blocks(x)


class SubNet(nn.Module):
    def __init__(self, channels, layers, kernel_size, first_col, dp_rates, save_memory,
                 block_type=ConvNextBlock) -> None:
        super().__init__()
        shortcut_scale_init_value = 0.5
        self.save_memory = save_memory
        self.alpha0 = nn.Parameter(shortcut_scale_init_value * torch.ones((1, channels[0], 1, 1)), requires_grad=True)
        self.alpha1 = nn.Parameter(shortcut_scale_init_value * torch.ones((1, channels[1], 1, 1)), requires_grad=True)
        self.alpha2 = nn.Parameter(shortcut_scale_init_value * torch.ones((1, channels[2], 1, 1)), requires_grad=True)
        self.alpha3 = nn.Parameter(shortcut_scale_init_value * torch.ones((1, channels[3], 1, 1)), requires_grad=True)

        self.level0 = Level(0, channels, layers, kernel_size, first_col, dp_rates, block_type=block_type)
        self.level1 = Level(1, channels, layers, kernel_size, first_col, dp_rates, block_type=block_type)
        self.level2 = Level(2, channels, layers, kernel_size, first_col, dp_rates, block_type=block_type)
        self.level3 = Level(3, channels, layers, kernel_size, first_col, dp_rates, block_type=block_type)

    def _forward_nonreverse(self, *args):
        x, c0, c1, c2, c3 = args
        c0 = self.alpha0 * c0 + self.level0(x, c1)
        c1 = self.alpha1 * c1 + self.level1(c0, c2)
        c2 = self.alpha2 * c2 + self.level2(c1, c3)
        c3 = self.alpha3 * c3 + self.level3(c2, None)
        return c0, c1, c2, c3

    def _forward_reverse(self, *args):
        local_funs = [self.level0, self.level1, self.level2, self.level3]
        alpha = [self.alpha0, self.alpha1, self.alpha2, self.alpha3]
        _, c0, c1, c2, c3 = ReverseFunction.apply(local_funs, alpha, *args)
        return c0, c1, c2, c3

    def forward(self, *args):
        if getattr(self, 'disable_same_scale_shortcut', False):
            x, c0, c1, c2, c3 = args
            c0 = self.level0(x, c1)
            c1 = self.level1(c0, c2)
            c2 = self.level2(c1, c3)
            c3 = self.level3(c2, None)
            return c0, c1, c2, c3
        self._clamp_abs(self.alpha0.data, 1e-3)
        self._clamp_abs(self.alpha1.data, 1e-3)
        self._clamp_abs(self.alpha2.data, 1e-3)
        self._clamp_abs(self.alpha3.data, 1e-3)
        if self.save_memory:
            return self._forward_reverse(*args)
        return self._forward_nonreverse(*args)

    def _clamp_abs(self, data, value):
        with torch.no_grad():
            sign = data.sign()
            data.abs_().clamp_(value)
            data *= sign


class StarReLU(nn.Module):
    def __init__(self, scale_value=1.0, bias_value=0.0, scale_learnable=True, bias_learnable=True,
                 mode=None, inplace=True):
        super().__init__()
        self.relu = nn.ReLU(inplace=inplace)
        self.scale = nn.Parameter(scale_value * torch.ones(1), requires_grad=scale_learnable)
        self.bias = nn.Parameter(bias_value * torch.ones(1), requires_grad=bias_learnable)

    def forward(self, x):
        return self.scale * self.relu(x) ** 2 + self.bias


class DataStatsEstimator(nn.Module):
    """
    数据感知 prompt estimator：从输入波场估计 out_dim 维的抽象特性摘要。

    这个摘要通过端到端训练学到，不对应显式的物理量，
    但会驱动主网络根据样本特性自适应调整处理策略。
    用于 prompt_mode='data_aware' 场景。
    """

    def __init__(self, in_channels=1, out_dim=6, hidden=64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, hidden // 4, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(4, hidden // 4),
            nn.GELU(),
            nn.Conv2d(hidden // 4, hidden // 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden // 2),
            nn.GELU(),
            nn.Conv2d(hidden // 2, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.pool(feat)
        return self.head(feat)

# ==================== 主网络  ====================
@ARCH_REGISTRY.register()
class RSNet(nn.Module):
    """
    地震波场分离专用版本

    Args:
        in_channels  (int): 输入通道数，默认 1
        out_channels (int): 每路输出的通道数，默认 1
        output_mode  (str):
            'direct'   - 直接预测上行波和下行波两路 (B, 2, H, W)
                         训练时建议加守恒损失: loss_cons = ||up + down - x_in||
            'residual' - 只预测上行波，下行波 = x_in - 上行波 (天然满足守恒)
        prompt_mode  (str):
            'learnable' - 可学习 token 替代 ConvNeXt 语义 (默认, 推荐)
            'identity'  - 跳过 prompt 调制
            'classifier'- 用原 ConvNeXt (地震数据不推荐)
        adapt_first_conv_to_1ch (bool):
            是否把 FocalNet 第一层 Conv 改为 1 通道。
            ★ 如果你加载的是单通道地震预训练权重，必须 True
    """

    def __init__(self, channels=[64, 128, 256, 512], layers=[2, 3, 6, 3], num_subnet=5, loss_col=4, kernel_size=3,
                 num_classes=1000, drop_path=0.0, save_memory=True,
                 inter_supv=True, head_init_scale=None,
                 pretrained_cols=16, pretrained_models=None,
                 in_channels=1,
                 out_channels=1,
                 output_mode='direct',  # 'direct' | 'residual'
                 prompt_mode='learnable',  # 'learnable' | 'identity' | 'classifier'
                 adapt_first_conv_to_1ch=True,  # ★ 单通道预训练必须 True
                 ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.output_mode = output_mode
        self.prompt_mode = prompt_mode
        self.num_subnet = num_subnet
        self.Loss_col = (loss_col + 1)

        assert output_mode in ('direct', 'residual', 'denoise_direct'), \
            f"unknown output_mode: {output_mode}"
        assert prompt_mode in ('learnable', 'identity', 'classifier', 'data_aware'), \
            f"unknown prompt_mode: {prompt_mode}"

        dp_rate = [x.item() for x in torch.linspace(0, drop_path, sum(layers))]

        for i in range(num_subnet):
            first_col = True if i == 0 else False
            self.add_module(f'subnet{str(i)}', SubNet(
                channels, layers, kernel_size, first_col,
                dp_rates=dp_rate, save_memory=save_memory,
                block_type=NAFBlock))

        channels.reverse()
        self.decoder_blocks = Decoder(depth=[1, 1, 1, 1], dim=channels, block_type=NAFBlock, kernel_size=3)

        # prompt 分支
        # prompt 分支
        self.prompt = nn.Sequential(
            nn.Linear(in_features=6, out_features=512),
            StarReLU(),
            nn.Linear(in_features=512, out_features=64),
            StarReLU(),
        )
        if prompt_mode == 'learnable':
            self.seismic_token = nn.Parameter(torch.zeros(1, 6))
            trunc_normal_(self.seismic_token, std=0.02)
        elif prompt_mode == 'data_aware':
            self.stats_estimator = DataStatsEstimator(
                in_channels=in_channels, out_dim=6, hidden=64
            )

        pretrained_cls_path = pretrained_models.pop('cls_model', None) if pretrained_models else None
        pretrained_base_network_path = pretrained_models.pop('base_network', None) if pretrained_models else None

        # baseball_adapter: 适配骨干输出通道到 RSNet 通道
        self.baseball_adapter = nn.ModuleList()
        self.baseball_adapter.append(nn.Conv2d(32, 64, kernel_size=1))  # stem: 32  -> 64
        self.baseball_adapter.append(nn.Conv2d(64, 64, kernel_size=1))  # c0:   64  -> 64
        self.baseball_adapter.append(nn.Conv2d(128, 128, kernel_size=1))  # c1:   128 -> 128
        self.baseball_adapter.append(nn.Conv2d(256, 256, kernel_size=1))  # c2:   256 -> 256
        self.baseball_adapter.append(nn.Conv2d(512, 512, kernel_size=1))  # c3:   512 -> 512

        # 构建 U-Net 编码器 backbone (替换原 FocalNet)
        self.baseball = UNetBackbone(in_channels=in_channels,extra_downscale=2)

        # ★ 关键：在加载预训练权重"之前"就把第一层改成单通道
        #   这样如果你的预训练权重就是 1 通道版，state_dict 可以严格对上
        # if adapt_first_conv_to_1ch and in_channels == 1:
        #     self._adapt_baseball_first_conv(target_in_ch=1)

        # classifier 分支 (仅 classifier 模式用)
        if prompt_mode == 'classifier':
            self.classifier = PretrainedConvNext()
            for param in self.classifier.parameters():
                param.requires_grad = False
            if pretrained_cls_path is not None:
                pretrained_cls_path = prepare_model_path(pretrained_cls_path)
                self.classifier.load_state_dict(
                    torch.load(pretrained_cls_path, map_location='cpu')['icnn'], strict=False)
        else:
            self.classifier = None

        # 加载 预训练权重 (你准备的单通道地震预训练)
        if pretrained_base_network_path is not None:
            import os
            if not os.path.isabs(pretrained_base_network_path):
                # Resolve relative to project root
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                pretrained_base_network_path = os.path.join(project_root, pretrained_base_network_path)
            print(f"[RSNet-UNet] 加载预训练权重: {pretrained_base_network_path}")
            if not os.path.exists(pretrained_base_network_path):
                raise FileNotFoundError(f"预训练权重不存在: {pretrained_base_network_path}")
            state_dict = torch.load(pretrained_base_network_path, map_location='cpu')
            # 兼容 {'model': ..., 'state_dict': ..., 'params': ...} 等各种包装
            if isinstance(state_dict, dict):
                for key in ('params', 'params_ema', 'model', 'state_dict', 'net'):
                    if key in state_dict and isinstance(state_dict[key], dict):
                        state_dict = state_dict[key]
                        break

            # 只保留 UNetBackbone 用到的 key (丢掉 up1-4/out/cb*)
            backbone_keys = set(self.baseball.state_dict().keys())
            filtered = {k: v for k, v in state_dict.items() if k in backbone_keys}

            missing, unexpected = self.baseball.load_state_dict(filtered, strict=False)
            print(f"[RSNet-UNet] 过滤后参与加载: {len(filtered)} / 预训练总 key: {len(state_dict)}")
            print(f"[RSNet-UNet] backbone 应有: {len(backbone_keys)}, "
                  f"成功匹配: {len(backbone_keys) - len(missing)}, "
                  f"未匹配(missing): {len(missing)}")
            if missing:
                print(f"[RSNet-UNet] missing keys: {missing}")
            if unexpected:
                print(f"[RSNet-UNet] unexpected keys: {unexpected}")

    # ---------- 骨干第一层 3ch -> 1ch 改造 ----------
    def _adapt_baseball_first_conv(self, target_in_ch=1):
        """把 FocalNet 的第一层 Conv (patch_embed) 改成 target_in_ch 通道。
        因为现在还没加载预训练权重，权重还是随机初始化，所以直接替换即可。
        加载预训练时 strict=False 会去对齐新的 shape。"""
        first_conv = None
        parent = None
        attr_name = None
        for name, m in self.baseball.named_modules():
            if isinstance(m, nn.Conv2d):
                first_conv = m
                # 找父模块
                parts = name.split('.')
                p = self.baseball
                for seg in parts[:-1]:
                    p = getattr(p, seg)
                parent = p
                attr_name = parts[-1]
                break
        if first_conv is None:
            print("[RSNet] 警告：在 baseball 中未找到 Conv2d，跳过第一层改造")
            return
        if first_conv.in_channels == target_in_ch:
            return  # 已经是目标通道数

        new_conv = nn.Conv2d(
            in_channels=target_in_ch,
            out_channels=first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            dilation=first_conv.dilation,
            groups=first_conv.groups,
            bias=first_conv.bias is not None,
        )
        # 这里不做权重迁移，等加载预训练 state_dict 时会覆盖
        setattr(parent, attr_name, new_conv)
        print(f"[RSNet] 已将 baseball 第一层 Conv 从 {first_conv.in_channels} 通道改为 {target_in_ch} 通道")

    # ---------- prompt 生成 ----------
    def _get_prompt_alpha(self, x_in, batch_size):
        if self.prompt_mode == 'classifier':
            inp = x_in.repeat(1, 3, 1, 1) if x_in.size(1) == 1 else x_in
            with torch.no_grad():
                self.classifier.eval()
                alpha = self.classifier(inp)
            return alpha
        elif self.prompt_mode == 'learnable':
            return self.seismic_token.expand(batch_size, -1)
        elif self.prompt_mode == 'data_aware':
            return self.stats_estimator(x_in)  # (B, 6)，每个样本独立
        else:
            return None

    # ---------- forward ----------
    def forward(self, x_in, prompt=True):
        """
        Args:
            x_in: (B, 1, H, W) 地震波场
        Returns:
            x_cls_out: [] (保留接口)
            x_img_out: list of (B, 2, H, W) 每个元素是 [上行波, 下行波] 沿通道拼接
                       列表长度 = Loss_col (多尺度深监督)
        """
        x_cls_out = []
        x_img_out = []


        # 1. 骨干提特征 (不做额外归一化, 网络内部 LayerNorm 会处理)
        x_base, x_stem = self.baseball(x_in)
        c0, c1, c2, c3 = x_base
        x_stem = self.baseball_adapter[0](x_stem)
        c0 = self.baseball_adapter[1](c0)
        c1 = self.baseball_adapter[2](c1)
        c2 = self.baseball_adapter[3](c2)
        c3 = self.baseball_adapter[4](c3)

        # 2. prompt 调制
        alpha = self._get_prompt_alpha(x_in, x_in.size(0))
        if alpha is not None:
            prompt_alpha = self.prompt(alpha).unsqueeze(-1).unsqueeze(-1)
            x = prompt_alpha * x_stem
        else:
            x = x_stem

        # 3. 可逆列迭代
        for i in range(self.num_subnet):
            c0, c1, c2, c3 = getattr(self, f'subnet{str(i)}')(x, c0, c1, c2, c3)
            if i > (self.num_subnet - self.Loss_col):
                # 解码输出 (B, C_dec, H, W)，C_dec 由 decoder 决定，通常 ≥ 2*out_channels
                dec = self.decoder_blocks(c3, c2, c1, c0)

                if self.output_mode == 'direct':
                    # 直接预测两路: [上行, 下行]
                    # 取 decoder 输出的前 2*out_channels 通道作为两路结果
                    # 保留原"输入-残差"的形式：上行 = x_in - dec[:1], 下行 = x_in - dec[1:2]
                    # 这里遵循原网络残差学习的思路 (decoder 学的是噪声/要减掉的部分)
                    dec = dec[:, :2 * self.out_channels, :, :]  # (B, 2, H, W)
                    residual_input = torch.cat([x_in, x_in], dim=-3)  # (B, 2, H, W)
                    out = residual_input - dec  # [up_pred, down_pred]
                    x_img_out.append(out)

                elif self.output_mode == 'residual':
                    # 只预测上行波，下行波 = x_in - 上行波 (天然守恒)
                    dec_up = dec[:, :self.out_channels, :, :]  # (B, 1, H, W)
                    up_wave = x_in - dec_up  # 上行波
                    down_wave = x_in - up_wave  # = dec_up, 天然满足守恒
                    out = torch.cat([up_wave, down_wave], dim=-3)  # (B, 2, H, W)
                    x_img_out.append(out)
                elif self.output_mode == 'denoise_direct':
                                        # 守恒和去噪由 loss 显式施加
                    dec = dec[:, :2 * self.out_channels, :, :]
                    x_img_out.append(dec)

        return x_cls_out, x_img_out

    def _init_weights(self, module):
        if isinstance(module, nn.Conv2d):
            trunc_normal_(module.weight, std=.02)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=.02)
            nn.init.constant_(module.bias, 0)

    def get_baseball_params(self):
        return self.baseball.parameters()

    def get_other_params(self):
        params = list(self.prompt.parameters()) \
                 + list(self.decoder_blocks.parameters()) \
                 + list(self.baseball_adapter.parameters())
        for i in range(self.num_subnet):
            params += list(getattr(self, f'subnet{i}').parameters())
        if self.prompt_mode == 'learnable':
            params += [self.seismic_token]
        elif self.prompt_mode == 'data_aware':
            params += list(self.stats_estimator.parameters())
        return params


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    inp = torch.randn((1, 1, 384, 384), device=device)

    model = RSNet(
        channels=[64, 128, 256, 512],
        layers=[2, 3, 6, 3],
        num_subnet=5,
        in_channels=1,
        out_channels=1,
        output_mode='direct',  # 波场分离用 direct + 守恒损失
        prompt_mode='data_aware',
        adapt_first_conv_to_1ch=True,  # 单通道预训练必须 True
        pretrained_models={},
    ).to(device).eval()

    with torch.no_grad():
        cls_out, img_out = model(inp)
    print(f"输入形状: {inp.shape}")
    print(f"输出数量(深监督): {len(img_out)}")
    print(f"每个输出形状: {img_out[0].shape}   # (B, 2, H, W) = [上行波, 下行波]")
