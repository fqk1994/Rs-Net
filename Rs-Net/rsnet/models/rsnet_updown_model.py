"""Up/down separation with unchanged RSNet, four spatial stages and final FK."""
import math
import torch

from rsnet.models.ps_v2_model import PSModelV2
from rsnet.losses.basic_loss import FKLoss
from rsnet.losses.ps_v2_loss import InverseAmplitudePixelLoss
from rsnet.utils.registry import MODEL_REGISTRY


def validate_updown_checkpoint(checkpoint):
    saved = checkpoint.get('hyper_parameters', {}).get('opt', {})
    if saved.get('model_type') != 'RSNetUpDownModel':
        raise ValueError('Expected an up/down checkpoint (RSNetUpDownModel); P/S checkpoints belong to inference.py/train.py.')


@MODEL_REGISTRY.register()
class RSNetUpDownModel(PSModelV2):
    """Internal p/s tensor keys are channel 0=up and channel 1=down."""

    def __init__(self, opt):
        super().__init__(opt)
        if any(self.lw[key] for key in ('perc_p', 'perc_s', 'perc_cons')):
            raise ValueError('Up/down uses FK loss; perceptual weights must all be zero.')
        count = self.net_g.num_subnet
        self.stage_weights = list(opt['train'].get('deep_supervision', {}).get(
            'stage_weights', [(i + 1) / count for i in range(count)]))
        if (len(self.stage_weights) != count or
                any(not math.isfinite(w) or w < 0 for w in self.stage_weights) or
                not any(self.stage_weights)):
            raise ValueError('Deep supervision requires one finite nonnegative weight per RSNet column.')

    def setup_losses(self):
        if self.cri_pix is None:
            self.cri_pix = InverseAmplitudePixelLoss(**self.opt['train'].get('pixel_opt', {}))
        if self.cri_fk is None:
            options = dict(self.opt['train'].get('fk_opt', {}))
            if options.pop('type', 'FKLoss') != 'FKLoss':
                raise ValueError('Up/down training uses FKLoss.')
            self.cri_fk = FKLoss(**options)

    def compute_loss_components(self, batch):
        inp, target_up, target_down = batch[:3]
        output = self.net_g.forward_components(inp)
        if len(output['stages']) != len(self.stage_weights):
            raise RuntimeError('RSNet column count differs from the deep-supervision weights.')
        components = {key: inp.new_zeros(()) for key in ('pix_p', 'pix_s', 'cons_l1', 'cons_mse')}
        self.last_stage_loss_components = []
        for weight, stage in zip(self.stage_weights, output['stages']):
            raw_error = stage['raw_p'].float() + stage['raw_s'].float() - inp.float()
            terms = {'pix_p': self.cri_pix(stage['p'], target_up),
                     'pix_s': self.cri_pix(stage['s'], target_down),
                     'cons_l1': raw_error.abs().mean(), 'cons_mse': raw_error.square().mean()}
            contributions = {key: weight * self.lw[key] * value for key, value in terms.items()}
            for key, value in contributions.items():
                components[key] = components[key] + value
            self.last_stage_loss_components.append({key: value.detach() for key, value in contributions.items()})
        for key, target in (('p', target_up), ('s', target_down)):
            weight = self.lw['fk_' + key]
            components['fk_' + key] = (weight * self.cri_fk(output[key], target)
                                      if weight else output[key].sum() * 0.)
        return components, output

    @staticmethod
    def loss_label(key):
        return {'pix_p': 'pix_up', 'pix_s': 'pix_down',
                'fk_p': 'fk_up', 'fk_s': 'fk_down'}.get(key, key)

    def training_step(self, batch, batch_idx):
        components, output = self.compute_loss_components(batch)
        total = sum(components.values())
        options = dict(on_step=True, on_epoch=True, sync_dist=True, batch_size=batch[0].shape[0])
        self.log('train/loss', total, prog_bar=True, **options)
        for key, loss in components.items():
            self.log(f'train/loss_{self.loss_label(key)}', loss, **options)
        with torch.no_grad():
            raw_error = output['raw_p'] + output['raw_s'] - batch[0]
            final_error = output['p'] + output['s'] - batch[0]
            self.log('diag/raw_reconstruction_rmse', raw_error.float().square().mean().sqrt(), **options)
            self.log('diag/final_reconstruction_max', final_error.abs().max(), **options)
        self.last_inp, self.last_target_p, self.last_target_s = batch[:3]
        self.last_output_p, self.last_output_s = output['p'], output['s']
        self.last_loss_components = {key: value.detach() for key, value in components.items()}
        for index, terms in enumerate(self.last_stage_loss_components, 1):
            for key, value in terms.items():
                self.log(f'train/stage_{index}/loss_{self.loss_label(key)}', value, **options)
        return total

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        inp, up, down = batch[:3]
        purpose = 'test' if self._trainer is not None and self.trainer.testing else 'val'
        output = self.get_evaluation_network(purpose).forward_components(inp)
        options = dict(on_epoch=True, sync_dist=True, batch_size=inp.shape[0], add_dataloader_idx=True)
        mse = []
        for key, name, target in (('p', 'up', up), ('s', 'down', down)):
            error = (output[key] - target).float().square().mean()
            self.log(f'val/mse_{name}', error, **options)
            if self.cri_fk is not None:
                self.log(f'val/fk_{name}', self.cri_fk(output[key], target), **options)
            mse.append(error)
        self.log('val/raw_cons_mse', (output['raw_p'] + output['raw_s'] - inp).float().square().mean(), **options)
        self.log('val/final_cons_max', (output['p'] + output['s'] - inp).abs().max(), **options)
        return {'val_loss': sum(mse)}
