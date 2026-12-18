"""Print optimizer-step windows and save paired physical-field plots."""
import json
import sys
from pathlib import Path
import time
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback


class UpDownTrainingProgress(Callback):
    def __init__(self, print_every_n_steps=10, plot_every_n_steps=1000):
        if min(print_every_n_steps, plot_every_n_steps) < 1:
            raise ValueError('Progress intervals must be positive.')
        self.print_interval, self.plot_interval = print_every_n_steps, plot_every_n_steps
        self._last_seen_step = 0
        self._last_print_step = 0
        self._window_start = None
        self._loss_sums = {}
        self._sample_count = 0

    def on_train_start(self, trainer, pl_module):
        self._last_seen_step = self._last_print_step = int(trainer.global_step)
        self._window_start = time.perf_counter()
        self._loss_sums, self._sample_count = {}, 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        count = int(batch[0].shape[0])
        for key, loss in pl_module.last_loss_components.items():
            value = loss.detach() * count
            self._loss_sums[key] = self._loss_sums.get(key, 0) + value
        self._sample_count += count
        step = int(trainer.global_step)
        # Accumulation batches do not advance optimizer global_step.
        if step <= self._last_seen_step:
            return
        self._last_seen_step = step
        if step % self.print_interval == 0:
            self._print_window(trainer, pl_module, step)
        if step % self.plot_interval == 0:
            self.save_plot(trainer, pl_module, batch, step)

    def _print_window(self, trainer, pl_module, step):
        # Synchronize only at reporting boundaries for meaningful GPU timing.
        if pl_module.device.type == 'cuda':
            torch.cuda.synchronize(pl_module.device)
        elapsed = time.perf_counter() - self._window_start
        means = {key: float(value / self._sample_count) for key, value in self._loss_sums.items()}
        total = sum(means.values())
        steps = step - self._last_print_step
        rates = '/'.join(f'{g["lr"]:.6g}' for g in trainer.optimizers[0].param_groups)
        terms = ' '.join(f'{pl_module.loss_label(key)}={value:.6f}' for key, value in means.items())
        pl_module.print(f'[step {step}] loss={total:.6f} {terms} '
                        f'lr={rates} | {steps} steps: {elapsed:.3f}s ({elapsed / steps:.3f}s/step)')
        sys.stdout.flush()
        self._last_print_step, self._window_start = step, time.perf_counter()
        self._loss_sums, self._sample_count = {}, 0

    @staticmethod
    def save_plot(trainer, pl_module, batch, step):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        # Re-run one sample after the optimizer update so the plot represents
        # the same weights as the checkpoint at this step.
        inp = batch[0][:1].detach()
        network = pl_module.get_evaluation_network('plot')
        using_ema = network is not pl_module.net_g
        was_training = network.training
        try:
            network.eval()
            with torch.no_grad():
                result = network.forward_components(inp)
        finally:
            network.train(was_training)
        arrays = {'input': inp[0, 0].float().cpu().numpy(),
                  'target_p': batch[1][0, 0].detach().float().cpu().numpy(),
                  'target_s': batch[2][0, 0].detach().float().cpu().numpy(),
                  'pred_p': result['p'][0, 0].float().cpu().numpy(),
                  'pred_s': result['s'][0, 0].float().cpu().numpy(),
                  'raw_p': result['raw_p'][0, 0].float().cpu().numpy(),
                  'raw_s': result['raw_s'][0, 0].float().cpu().numpy()}
        arrays['reconstruction'] = arrays['pred_p'] + arrays['pred_s']
        destination = pl_module.opt['path'].get('visualization')
        if not destination:
            destination = Path(pl_module.opt['path']['experiments_root']) / pl_module.opt['name'] / 'visualization'
        folder = Path(destination) / f'step_{step:09d}'
        folder.mkdir(parents=True, exist_ok=True)
        sample_name = str(batch[3][0])
        metadata = {'step': step, 'sample': sample_name,
                    'learning_rates': [group['lr'] for group in trainer.optimizers[0].param_groups],
                    'final_cons_max': float(np.abs(arrays['reconstruction'] - arrays['input']).max()),
                    'raw_cons_rmse': float(np.sqrt(np.mean((arrays['raw_p'] + arrays['raw_s'] - arrays['input'])**2))),
                    'units': 'Shared training normalization; no z-score, outlier removal or amplitude clipping for plots.',
                    'weights': 'EMA' if using_ema else 'online',
                    'task': 'updown', 'internal_p_channel': 'up', 'internal_s_channel': 'down',
                    'enforce_conservation': getattr(network, 'enforce_conservation', False),
                    'ema_decay': pl_module.ema_decay if using_ema else None,
                    'prediction_time': 'After the optimizer and EMA update at this step.'}
        np.savez_compressed(folder / 'fields.npz', **arrays)
        (folder / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        panels = [('input', 'Input Up+Down'), ('target_p', 'Target Up'), ('target_s', 'Target Down'),
                  ('reconstruction', 'Output Up+Down'), ('pred_p', 'Output Up'), ('pred_s', 'Output Down')]
        limit = max(max(float(np.abs(arrays[key]).max()) for key, _ in panels), 1e-8)
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
        try:
            fig.suptitle(f'Step {step} | {sample_name} | {metadata["weights"]}\nUp+Down reconstruction max error: {metadata["final_cons_max"]:.3e}')
            for ax, (key, title) in zip(axes.flat, panels):
                im = ax.imshow(arrays[key], cmap='seismic', vmin=-limit, vmax=limit,
                               aspect='auto', origin='upper', interpolation='nearest')
                ax.set(title=title, xlabel='Trace', ylabel='Time sample')
                fig.colorbar(im, ax=ax, shrink=.8)
            fig.savefig(folder / 'input_outputs.png', dpi=150)
        finally:
            plt.close(fig)
