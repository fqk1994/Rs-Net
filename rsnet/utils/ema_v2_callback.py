"""EMA updates once per optimizer step, before plots and checkpoint saves."""
from lightning.pytorch.callbacks import Callback


class EMAOptimizerStep(Callback):
    def __init__(self):
        self.last_step = 0

    def on_train_start(self, trainer, pl_module):
        self.last_step = int(trainer.global_step)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if step <= self.last_step:
            return
        if step != self.last_step + 1:
            raise RuntimeError('EMA requires one callback event per optimizer update.')
        pl_module.update_ema()
        self.last_step = step
