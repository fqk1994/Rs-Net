"""Cosine LR decay over optimizer updates, followed by a fixed floor."""
import math
from torch.optim.lr_scheduler import LRScheduler


class CosineAnnealingHoldLR(LRScheduler):
    def __init__(self, optimizer, decay_steps=100000, min_lr=1e-5, last_epoch=-1):
        if not isinstance(decay_steps, int) or decay_steps <= 0:
            raise ValueError('decay_steps must be a positive integer.')
        if not math.isfinite(min_lr) or min_lr < 0:
            raise ValueError('min_lr must be finite and nonnegative.')
        if any(group.get('initial_lr', group['lr']) < min_lr for group in optimizer.param_groups):
            raise ValueError('Initial learning rates must be at least min_lr.')
        self.decay_steps, self.min_lr = decay_steps, min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        progress = min(max(self.last_epoch, 0), self.decay_steps) / self.decay_steps
        factor = 0.5 * (1 + math.cos(math.pi * progress))
        return [self.min_lr + (base - self.min_lr) * factor for base in self.base_lrs]
