"""PS 波 (P/S) 分离训练逻辑。

与上下行波分离 (rsnet_model.py) 的训练流程完全一致，只是把两路输出的语义
换成 P 波 / S 波，并且把各项 loss 的组合权重提到了 config 里，方便单独调比例
而不影响上下行那条线。

通道约定: 网络输出 (B, 2, H, W)，通道 0 = P 波，通道 1 = S 波。
S 标签的极性由 dataset_ps 在合成输入前统一处理；此处直接监督带符号的标签，
不再次取负，重建约束仍为 output_p + output_s = target_p + target_s。
"""
import torch

from rsnet.utils.registry import MODEL_REGISTRY
from rsnet.models.base_model import BaseModel

# loss 组合权重的默认值 (与上下行版本 rsnet_model.py 保持一致，便于对照实验)
DEFAULT_LOSS_WEIGHTS = {
    'pix_p': 1.5,      # 像素域 P 波
    'pix_s': 1.0,      # 像素域 S 波
    'pix_cons': 0.8,   # 像素域重建约束 (P + S ≈ 输入总场)
    'fk_p': 1.0,       # f-k 域 P 波
    'fk_s': 0.8,       # f-k 域 S 波
    'fk_cons': 0.6,    # f-k 域重建约束
    'perc_p': 1.0,     # 感知损失 P 波
    'perc_s': 0.8,     # 感知损失 S 波
    'perc_total': 30.0,  # 感知损失整体放大系数
}


@MODEL_REGISTRY.register()
class PSModel(BaseModel):
    """P 波 / S 波分离的 Lightning 训练模块。

    复用 archs/rsnet_arch.py 里的 RSNet (output_mode: denoise_direct)，
    网络本身与任务无关，只输出 2 个通道；P/S 的语义由本文件的监督方式决定。
    """

    def __init__(self, opt):
        super().__init__(opt)
        self.cri_pix = None
        self.cri_nmse = None
        self.cri_fk = None

        # LPIPS 等带预训练参数的感知损失存在 list 里, 不作为子模块注册,
        # 避免其冻结权重进入 checkpoint。通过 cri_perceptual property 访问。
        self._cri_perceptual_holder = []

        # loss 组合权重: config 里没写的项用 DEFAULT_LOSS_WEIGHTS 兜底
        self.lw = dict(DEFAULT_LOSS_WEIGHTS)
        self.lw.update(self.opt['train'].get('loss_weights', None) or {})

    @property
    def cri_perceptual(self):
        """感知损失。存放在 list 中以避免被 Lightning 注册为子模块。"""
        if not self._cri_perceptual_holder:
            return None
        cri = self._cri_perceptual_holder[0]
        # 手动跟随 LightningModule 的设备 (不是子模块, 不会被自动迁移)
        if next(cri.parameters(), None) is not None:
            if next(cri.parameters()).device != self.device:
                cri.to(self.device)
        return cri

    def setup_losses(self):
        """按 config 构建各项 loss，没配置的就是 None，对应分支自动跳过。"""
        from rsnet.losses import build_loss

        if getattr(self, 'cri_pix', None) is None:
            if self.opt['train'].get('pixel_opt'):
                self.cri_pix = build_loss(self.opt['train']['pixel_opt'])
        if getattr(self, 'cri_nmse', None) is None:
            if self.opt['train'].get('nmse_opt'):
                self.cri_nmse = build_loss(self.opt['train']['nmse_opt'])
            else:
                self.cri_nmse = None
        if not self._cri_perceptual_holder:
            if self.opt['train'].get('perceptual_opt'):
                # 存进 list 而非直接赋值, 绕过 nn.Module.__setattr__ 的子模块自动
                # 注册: LPIPS/VGG 骨干是冻结的预训练权重, 不需要进 state_dict,
                # 否则每份 checkpoint 会多存数百 MB。设备迁移见 cri_perceptual。
                self._cri_perceptual_holder.append(
                    build_loss(self.opt['train']['perceptual_opt']))
        if getattr(self, 'cri_fk', None) is None:
            # PS 分离默认不启用 fk_opt (config 里注释掉即可), 保留分支便于随时打开
            if self.opt['train'].get('fk_opt'):
                self.cri_fk = build_loss(self.opt['train']['fk_opt'])
            else:
                self.cri_fk = None

    def training_step(self, batch, batch_idx):
        """训练步骤。batch = (input, target_p, target_s, filename)。"""
        # --- 输入 ---
        inp = batch[0]
        target_p = batch[1]
        target_s = batch[2]
        target_full = target_p + target_s  # 重建约束的参考总场

        # --- Forward ---
        x_cls_out, x_img_out = self.net_g(inp)
        output_p = x_img_out[-1][:, :1, ...]
        output_s = x_img_out[-1][:, 1:, ...]

        # --- 逐 subnet 计算像素域 loss (深监督) ---
        pix_p_list, pix_s_list, pix_cons_list = [], [], []
        for out_imgs in x_img_out:
            out_p = out_imgs[:, :1, ...]
            out_s = out_imgs[:, 1:, ...]
            pix_p_list.append(self.cri_pix(out_p, target_p))
            pix_s_list.append(self.cri_pix(out_s, target_s))
            pix_cons_list.append(self.cri_pix(out_p + out_s, target_full))

        # --- 加权汇总 ---
        l_pix_p = self.calculate_weighted_loss(pix_p_list)
        l_pix_s = self.calculate_weighted_loss(pix_s_list)
        l_pix_cons = self.calculate_weighted_loss(pix_cons_list)

        l_pix_total = (self.lw['pix_p'] * l_pix_p
                       + self.lw['pix_s'] * l_pix_s
                       + self.lw['pix_cons'] * l_pix_cons)
        l_g_total = l_pix_total

        # --- f-k 域 loss (只算最后一个 subnet) ---
        l_fk = None
        l_fk_p, l_fk_s, l_fk_cons = None, None, None
        if self.cri_fk is not None:
            l_fk_p = self.cri_fk(output_p, target_p)
            l_fk_s = self.cri_fk(output_s, target_s)
            l_fk_cons = self.cri_fk(output_p + output_s, target_full)
            l_fk = (self.lw['fk_p'] * l_fk_p
                    + self.lw['fk_s'] * l_fk_s
                    + self.lw['fk_cons'] * l_fk_cons)
            l_g_total = l_g_total + l_fk

        # --- 感知损失 (只算最后一个 subnet, 不含重建项) ---
        l_perc = None
        l_perc_p, l_perc_s = None, None
        if self.cri_perceptual is not None:
            l_perc_p = self.cri_perceptual(output_p, target_p)
            l_perc_s = self.cri_perceptual(output_s, target_s)
            if isinstance(l_perc_p, tuple):
                l_perc_p = l_perc_p[0] if l_perc_p[0] is not None else 0
                l_perc_s = l_perc_s[0] if l_perc_s[0] is not None else 0
            l_perc = self.lw['perc_p'] * l_perc_p + self.lw['perc_s'] * l_perc_s
            l_g_total = l_g_total + self.lw['perc_total'] * l_perc

        if batch_idx < 5:
            print(f'pix={l_pix_total.item():.4f} '
                  f'fk={(l_fk.item() if l_fk is not None else None)} '
                  f'total={l_g_total.item():.4f}')

        # ========== 日志 ==========
        log_kwargs = dict(on_step=True, on_epoch=True, logger=True, sync_dist=True)
        self.log('train/loss', l_g_total, prog_bar=True, **log_kwargs)

        # pixel
        self.log('train/loss_pix_p', l_pix_p, **log_kwargs)
        self.log('train/loss_pix_s', l_pix_s, **log_kwargs)
        self.log('train/loss_pix_cons', l_pix_cons, **log_kwargs)
        self.log('train/last_pix_p', pix_p_list[-1], **log_kwargs)
        self.log('train/last_pix_s', pix_s_list[-1], **log_kwargs)
        self.log('train/last_pix_cons', pix_cons_list[-1], **log_kwargs)

        # f-k
        if l_fk is not None:
            self.log('train/loss_fk', l_fk, **log_kwargs)
            self.log('train/loss_fk_p', l_fk_p, **log_kwargs)
            self.log('train/loss_fk_s', l_fk_s, **log_kwargs)
            self.log('train/loss_fk_cons', l_fk_cons, **log_kwargs)

        # perceptual
        if l_perc is not None:
            self.log('train/loss_perc', l_perc, **log_kwargs)
            self.log('train/loss_perc_p', l_perc_p, **log_kwargs)
            self.log('train/loss_perc_s', l_perc_s, **log_kwargs)

        # ========== 诊断量 ==========
        with torch.no_grad():
            eps = 1e-8
            rms_pred_p = torch.sqrt((output_p ** 2).mean() + eps)
            rms_pred_s = torch.sqrt((output_s ** 2).mean() + eps)
            rms_gt_p = torch.sqrt((target_p ** 2).mean() + eps)
            rms_gt_s = torch.sqrt((target_s ** 2).mean() + eps)
            self.log('diag/rms_ratio_p', rms_pred_p / rms_gt_p, **log_kwargs)
            self.log('diag/rms_ratio_s', rms_pred_s / rms_gt_s, **log_kwargs)

            rel_err_p = torch.sqrt(((output_p - target_p) ** 2).mean() + eps) / rms_gt_p
            rel_err_s = torch.sqrt(((output_s - target_s) ** 2).mean() + eps) / rms_gt_s
            self.log('diag/rel_err_p', rel_err_p, prog_bar=True, **log_kwargs)
            self.log('diag/rel_err_s', rel_err_s, **log_kwargs)

            rms_inp = torch.sqrt((inp ** 2).mean() + eps)
            self.log('diag/rms_input', rms_inp, **log_kwargs)

            # loss 占比监控
            total_detach = l_g_total.detach() + 1e-12
            self.log('diag/ratio_pix', l_pix_total.detach() / total_detach, **log_kwargs)
            if l_fk is not None:
                self.log('diag/ratio_fk', l_fk.detach() / total_detach, **log_kwargs)
            if l_perc is not None:
                self.log('diag/ratio_perc',
                         (self.lw['perc_total'] * l_perc).detach() / total_detach, **log_kwargs)

        # ========== 可视化 buffer ==========
        self.last_inp = inp
        self.last_output_p = output_p
        self.last_output_s = output_s
        self.last_target_p = target_p
        self.last_target_s = target_s

        return l_g_total

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        inp = batch[0]
        target_p = batch[1]
        target_s = batch[2]

        x_cls_out, x_img_out = self.net_g(inp)
        pred_p = x_img_out[-1][:, :1, ...]
        pred_s = x_img_out[-1][:, 1:, ...]

        eps = 1e-8
        mse_p = torch.mean((pred_p - target_p) ** 2)
        mse_s = torch.mean((pred_s - target_s) ** 2)

        # 数据范围自适应的 PSNR (不假设 [0,1])，以 target 的最大绝对值作为峰值
        peak_p = target_p.abs().max() + eps
        peak_s = target_s.abs().max() + eps
        psnr_p = 10 * torch.log10(peak_p ** 2 / (mse_p + eps))
        psnr_s = 10 * torch.log10(peak_s ** 2 / (mse_s + eps))

        # 相对误差 (最诚实的指标)
        rms_gt_p = torch.sqrt((target_p ** 2).mean() + eps)
        rms_gt_s = torch.sqrt((target_s ** 2).mean() + eps)
        rel_p = torch.sqrt(mse_p + eps) / rms_gt_p
        rel_s = torch.sqrt(mse_s + eps) / rms_gt_s

        # 注意: key 要和 config 里 checkpoint.monitor 对应
        log_kwargs = dict(on_epoch=True, logger=True, sync_dist=True, add_dataloader_idx=False)
        self.log('metrics/average/psnr_p', psnr_p, **log_kwargs)
        self.log('metrics/average/psnr_s', psnr_s, **log_kwargs)
        self.log('metrics/average/rel_p', rel_p, **log_kwargs)
        self.log('metrics/average/rel_s', rel_s, **log_kwargs)
        # 可供 checkpoint 监控的 key (越大越好), 临时用 -rel_p 代替 ssim
        self.log('metrics/average/ssim_p', -rel_p, **log_kwargs)

        return {'val_loss': mse_p + mse_s}

    def testing(self, inp):
        if self.use_ema:
            model = self.ema_model
        else:
            model = self.net_g
        with torch.no_grad():
            x_cls_out, x_img_out = model(inp)
            output_p, output_s = x_img_out[-1][:, :1, ...], x_img_out[-1][:, 1:, ...]
            self.output = [output_p, output_s]

    def configure_optimizer_params(self):
        """配置优化器参数分组 (骨干与其余部分用不同 lr)。"""
        train_opt = self.opt['train']

        params_lr = [
            {'params': self.net_g.get_baseball_params(), 'lr': train_opt['optim_g']['baseball_lr']},
            {'params': self.net_g.get_other_params(), 'lr': train_opt['optim_g']['other_lr']},
        ]

        optim_type = train_opt['optim_g']['type']
        optim_config = {k: v for k, v in train_opt['optim_g'].items()
                        if k not in ['type', 'baseball_lr', 'other_lr']}

        return {
            'optim_type': optim_type,
            'params': params_lr,
            **optim_config,
        }

    def calculate_weighted_loss(self, loss_list):
        """多尺度 (逐 subnet) 深监督加权: 越深的列权重越大, 4 列时为 0.25/0.5/0.75/1.0。"""
        weights = [i / len(loss_list) for i in range(1, len(loss_list) + 1)]
        while len(weights) < len(loss_list):
            weights.append(1.0)
        weights = weights[:len(loss_list)]
        return sum(w * loss for w, loss in zip(weights, loss_list))
