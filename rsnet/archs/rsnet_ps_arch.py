"""Adapt the unchanged v1 RSNet to the current v2 training/SGY interface."""
from copy import deepcopy

import torch
import torch.nn.functional as F

from rsnet.archs.rsnet_arch import RSNet
from rsnet.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class RSNetPS(RSNet):
    """Keep v1 RSNet internals and expose its direct P/S predictions.

    All four column predictions are exposed as (B,2,H,W) tensors. P/S are
    channels of the original shared decoder_blocks, with no added P/S heads.
    """
    def __init__(self, enforce_conservation=False, disable_input_modulation=False,
                 disable_column_shortcuts=False, **rsnet_options):
        if rsnet_options.get('output_mode','denoise_direct') != 'denoise_direct':
            raise ValueError('RSNetPS requires output_mode=denoise_direct.')
        if rsnet_options.get('in_channels',1) != 1 or rsnet_options.get('out_channels',1) != 1:
            raise ValueError('RSNetPS requires one input channel and one channel per P/S field.')
        rsnet_options.setdefault('output_mode','denoise_direct')
        # The v1 constructor reverses channels and pops pretrained options.
        # Isolate those mutations from the config saved in checkpoints.
        super().__init__(**deepcopy(rsnet_options))
        self.enforce_conservation = enforce_conservation
        # Apply ablations after initialization so shared parameters have the
        # same seed-dependent initial values across the experimental groups.
        if disable_input_modulation:
            self.prompt_mode = 'identity'
            self.prompt.requires_grad_(False)
            if hasattr(self, 'stats_estimator'):
                self.stats_estimator.requires_grad_(False)
            if hasattr(self, 'seismic_token'):
                self.seismic_token.requires_grad_(False)
        if disable_column_shortcuts:
            for index in range(1, self.num_subnet):
                subnet = getattr(self, f'subnet{index}')
                subnet.disable_same_scale_shortcut = True
                subnet.save_memory = False
                for level in range(4):
                    getattr(subnet, f'alpha{level}').requires_grad_(False)

    def forward_components(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or min(x.shape[-2:]) < 1:
            raise ValueError('Expected (B,1,time,trace) with nonempty spatial axes.')
        h,w = x.shape[-2:]
        # V1's U-Net and column fusion need multiples of 16. The existing
        # 128x128 training samples take the unchanged v1 path without padding.
        ph,pw = (-h)%16,(-w)%16
        padded = F.pad(x,(0,pw,0,ph),mode='replicate') if ph or pw else x
        _,predictions = super().forward(padded)
        if not predictions:
            raise RuntimeError('RSNet must emit a decoded P/S prediction.')
        if len(predictions) != self.num_subnet:
            raise RuntimeError('Each RSNet column must emit a prediction for deep supervision.')
        stages=[]
        for prediction in predictions:
            if prediction.shape[:2] != (x.shape[0],2) or prediction.shape[-2:] != padded.shape[-2:]:
                raise RuntimeError(f'Unexpected RSNet output shape {tuple(prediction.shape)}.')
            raw_p,raw_s = prediction[:,:1,:h,:w],prediction[:,1:2,:h,:w]
            if self.enforce_conservation:
                p = raw_p + .5*(x-raw_p-raw_s)
                s = x-p
            else:
                p,s = raw_p,raw_s
            stages.append({'raw_p':raw_p,'raw_s':raw_s,'p':p,'s':s})
        return {**stages[-1],'stages':stages}

    def forward(self, x):
        result = self.forward_components(x)
        return [],[torch.cat((stage['p'],stage['s']),dim=1) for stage in result['stages']]
