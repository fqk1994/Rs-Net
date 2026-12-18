"""HRNet P/S training with conservation and bounded amplitude weighting."""
import math
import copy
import torch
from rsnet.models.ps_model import PSModel
from rsnet.losses.ps_v2_loss import InverseAmplitudePixelLoss, MaskedLPIPSLoss, FKAmplitudeLoss
from rsnet.utils.registry import MODEL_REGISTRY


V2_WEIGHTS = {'pix_p': 1.0, 'pix_s': 1.2, 'cons_l1': 0.8, 'cons_mse': 0.8,
              'perc_p': 0.05, 'perc_s': 0.05, 'perc_cons': 0.05,
              'fk_p': 0.0, 'fk_s': 0.0}


@MODEL_REGISTRY.register()
class PSModelV2(PSModel):
    def __init__(self, opt):
        super().__init__(opt)
        self.lw = dict(V2_WEIGHTS)
        specified = opt['train'].get('loss_weights', {})
        unknown = set(specified) - set(self.lw)
        if unknown:
            raise ValueError(f'Unknown v2 loss weights: {sorted(unknown)}')
        self.lw.update(specified)
        if any(not math.isfinite(v) or v < 0 for v in self.lw.values()):
            raise ValueError('Loss weights must be finite and nonnegative.')
        self.initialize_ema()

    def initialize_ema(self):
        config = self.opt['train'].get('ema', {})
        self.use_ema = config.get('enabled', False)
        self.ema_decay = config.get('decay', 0.9996)
        if not math.isfinite(self.ema_decay) or not 0 <= self.ema_decay < 1:
            raise ValueError('EMA decay must be finite and in [0,1).')
        if self.use_ema:
            self.ema_model = copy.deepcopy(self.net_g).requires_grad_(False).eval()
            self.register_buffer('ema_updates', torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update_ema(self):
        if not self.use_ema:
            return
        for ema, online in zip(self.ema_model.parameters(), self.net_g.parameters()):
            ema.mul_(self.ema_decay).add_(online.detach(), alpha=1 - self.ema_decay)
        for ema, online in zip(self.ema_model.buffers(), self.net_g.buffers()):
            ema.copy_(online)
        self.ema_updates.add_(1)
        self.ema_model.eval()

    def get_evaluation_network(self, purpose='val'):
        config = self.opt['train'].get('ema', {})
        if getattr(self, 'use_ema', False) and config.get(f'use_for_{purpose}', True):
            return self.ema_model
        return self.net_g

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, 'use_ema', False):
            self.ema_model.eval()
        return self

    def on_save_checkpoint(self, checkpoint):
        if self.use_ema:
            checkpoint['ema_decay'] = self.ema_decay

    def on_load_checkpoint(self, checkpoint):
        if self.use_ema:
            state = checkpoint['state_dict']
            if not any(key.startswith('ema_model.') for key in state):
                # Older v2 checkpoints initialize EMA from their online weights.
                state.update({'ema_model.' + key.removeprefix('net_g.'): value.clone()
                              for key, value in list(state.items()) if key.startswith('net_g.')})
                state['ema_updates'] = torch.zeros_like(self.ema_updates)
                from lightning.pytorch.utilities.rank_zero import rank_zero_info
                rank_zero_info('Checkpoint has no EMA; initialized EMA from the checkpoint online weights.')
            elif 'ema_decay' in checkpoint and checkpoint['ema_decay'] != self.ema_decay:
                raise ValueError('Checkpoint EMA decay differs from the configured decay.')

    def setup_losses(self):
        if self.cri_pix is None:
            self.cri_pix = InverseAmplitudePixelLoss(**self.opt['train'].get('pixel_opt', {}))
        perceptual_enabled = any(self.lw[key] for key in ('perc_p', 'perc_s', 'perc_cons'))
        if perceptual_enabled and not self._cri_perceptual_holder:
            self._cri_perceptual_holder.append(MaskedLPIPSLoss(**self.opt['train'].get('perceptual_opt', {})))
        elif not perceptual_enabled:
            self._cri_perceptual_holder.clear()
        if self.cri_fk is None:
            self.cri_fk = FKAmplitudeLoss(**self.opt['train'].get('fk_opt', {}))

    def perceptual_loss_components(self, output, inp, target_p, target_s):
        # Zero coefficients disable VGG inference and its autograd graph entirely.
        pairs = (('perc_p', output['p'], target_p),
                 ('perc_s', output['s'], target_s),
                 ('perc_cons', output['raw_p'] + output['raw_s'], inp))
        return {key: (self.lw[key] * self.cri_perceptual(prediction, target)
                      if self.lw[key] else inp.new_zeros(()))
                for key, prediction, target in pairs}

    def compute_loss_components(self, batch):
        inp, target_p, target_s = batch[:3]
        output = self.net_g.forward_components(inp)
        raw_sum = output['raw_p'] + output['raw_s']
        # The raw reconstruction must learn conservation; final projection alone
        # would make all three reconstruction losses identically zero.
        components = {
            'pix_p': self.lw['pix_p'] * self.cri_pix(output['p'], target_p),
            'pix_s': self.lw['pix_s'] * self.cri_pix(output['s'], target_s),
            'cons_l1': self.lw['cons_l1'] * (raw_sum.float() - inp.float()).abs().mean(),
            'cons_mse': self.lw['cons_mse'] * (raw_sum.float() - inp.float()).square().mean(),
        }
        components.update(self.perceptual_loss_components(output, inp, target_p, target_s))
        # Older checkpoint configs default to zero FK weights; no new state is
        # introduced, so strict state_dict loading remains compatible.
        for key, target in (('p', target_p), ('s', target_s)):
            weight = self.lw['fk_' + key]
            components['fk_' + key] = (weight * self.cri_fk(output[key], target)
                                       if weight else output[key].sum() * 0.)
        return components, output

    def training_step(self, batch, batch_idx):
        components, output = self.compute_loss_components(batch)
        total = sum(components.values())
        log_options = dict(on_step=True, on_epoch=True, sync_dist=True, batch_size=batch[0].shape[0])
        self.log('train/loss', total, prog_bar=True, **log_options)
        for key, loss in components.items():
            self.log(f'train/loss_{key}', loss, **log_options)
        with torch.no_grad():
            raw_error = output['raw_p'] + output['raw_s'] - batch[0]
            final_error = output['p'] + output['s'] - batch[0]
            self.log('diag/raw_reconstruction_rmse', raw_error.float().square().mean().sqrt(), **log_options)
            self.log('diag/final_reconstruction_max', final_error.abs().max(), **log_options)
            if self.cri_perceptual is not None:
                for key, target, prediction in [('p', batch[1], output['p']), ('s', batch[2], output['s'])]:
                    mask = self.cri_perceptual.prepare_pair(prediction, target)[2]
                    self.log(f'diag/lpips_masked_fraction_{key}', 1 - mask.float().mean(), **log_options)
        self.last_inp, self.last_target_p, self.last_target_s = batch[:3]
        self.last_output_p, self.last_output_s = output['p'], output['s']
        self.last_loss_components = {key: value.detach() for key, value in components.items()}
        return total

    def configure_optimizers(self):
        from rsnet.utils.cosine_hold import CosineAnnealingHoldLR
        optimizer = self.get_optimizer(**self.configure_optimizer_params())
        config = self.opt['train']['scheduler']
        if config.get('type') != 'CosineAnnealingHoldLR':
            raise ValueError('v2 uses the optimizer-step CosineAnnealingHoldLR scheduler.')
        scheduler = CosineAnnealingHoldLR(optimizer,
                                         decay_steps=config.get('decay_steps', 100000),
                                         min_lr=config.get('min_lr', 1e-5))
        return {'optimizer': optimizer,
                'lr_scheduler': {'scheduler': scheduler, 'interval': 'step', 'frequency': 1}}

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        inp, target_p, target_s = batch[:3]
        purpose = 'test' if self._trainer is not None and self.trainer.testing else 'val'
        output = self.get_evaluation_network(purpose).forward_components(inp)
        options = dict(on_epoch=True, sync_dist=True, batch_size=inp.shape[0], add_dataloader_idx=True)
        p_mse = (output['p'] - target_p).float().square().mean()
        s_mse = (output['s'] - target_s).float().square().mean()
        self.log('val/mse_p', p_mse, **options)
        self.log('val/mse_s', s_mse, **options)
        if getattr(self, 'cri_fk', None) is not None:
            self.log('val/fk_p', self.cri_fk(output['p'], target_p), **options)
            self.log('val/fk_s', self.cri_fk(output['s'], target_s), **options)
        self.log('val/raw_cons_mse', (output['raw_p'] + output['raw_s'] - inp).float().square().mean(), **options)
        self.log('val/final_cons_max', (output['p'] + output['s'] - inp).abs().max(), **options)
        return {'val_loss': p_mse + s_mse}

    def on_validation_epoch_end(self):
        # v2 logs signed physical fields directly rather than image-range metrics.
        pass
