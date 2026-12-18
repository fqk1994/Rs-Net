#!/usr/bin/env python
"""PS 波 (P/S) 分离训练入口。

与上下行波分离入口 (train_fqk.py) 结构一致，区别只在于：
  - 数据来自 data_ps (target_p / target_s)
  - config 用 options/train_ps.yml，model_type: PSModel

用法::

    python -m rsnet.tools.train_ps --config options/train_ps.yml
    python -m rsnet.tools.train_ps --config options/train_ps.yml --resume
    python -m rsnet.tools.train_ps --config options/train_ps.yml --test_only path/to.ckpt
"""
import os
import argparse
import yaml
import torch
import numpy as np
import random
from datetime import datetime

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities import rank_zero_info
from torch.utils.data import DataLoader
from pathlib import Path
import json

from rsnet.models import build_model
from rsnet.data.normalize_wrapper import NormalizedDataset
from rsnet.data.weak_filter import WeakSampleFilteredDataset

# ---- PS 分离的 mat 数据加载函数 (target_p + target_s, 输入 = 两者相加) ----
from rsnet.data.data_ps import (
    get_ps_training_data,
    get_ps_validation_data,
    get_ps_test_data,
)


# =====================================================================
#   命令行参数
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description='Train or test a P/S wave separation model using Lightning'
    )
    parser.add_argument('--config', type=str, required=True, help='Config file path')
    parser.add_argument('--seed', type=int, default=None, help='Random seed, overrides config if provided')
    parser.add_argument('--test_only', type=str, default=None,
                        help='Only test the model with the given checkpoint, overrides config')
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument('--resume', nargs='?', const='_FIND_LAST_', default=None,
                              help='Override automatic last.ckpt resume; optionally specify a checkpoint path.')
    resume_group.add_argument('--fresh', action='store_true', help='Start a new run without loading any checkpoint.')
    parser.add_argument('--override', nargs='+', default=[],
                        help='Override config options, format: key=value (supports dot notation, '
                             'e.g. train.loss_weights.pix_s=1.2)')
    return parser.parse_args()


# =====================================================================
#   工具函数
# =====================================================================
def setup_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def resolve_resume_checkpoint(config, args):
    """Resume the newest last checkpoint, including Lightning versioned names."""
    if getattr(args, 'test_only', None) or getattr(args, 'fresh', False):
        return None
    last = Path(config['path']['experiments_root']) / config['name'] / 'checkpoints' / 'last.ckpt'
    # Moving the checkpoint directory can make Lightning write last-v1.ckpt
    # while the copied last.ckpt remains at the original recovery step.
    candidates = [p for p in last.parent.glob('last*.ckpt') if p.is_file() and (
        p.name == 'last.ckpt' or (
            p.stem.startswith('last-v') and p.stem[6:].isdigit()))]
    latest = max(candidates, key=lambda p: p.stat().st_mtime_ns) if candidates else last
    requested = getattr(args, 'resume', None)
    explicit = config['path'].get('resume_state')
    if requested is not None:
        selected = latest if requested == '_FIND_LAST_' else Path(requested)
    elif explicit:
        selected = Path(explicit)
    elif config['path'].get('auto_resume', True) and latest.is_file():
        selected = latest
    else:
        return None
    if not selected.is_file():
        raise FileNotFoundError(f'Resume checkpoint not found: {selected}')
    return str(selected.resolve())


def process_config_overrides(config, args):
    if args.seed is not None:
        config['manual_seed'] = args.seed
    if args.test_only:
        config['test_only'] = True

    for override in args.override:
        if '=' not in override:
            print(f"Warning: Ignoring malformed override '{override}'. Format should be key=value")
            continue
        key, value = override.split('=', 1)
        try:
            import ast
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        keys = key.split('.')
        current = config
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        current[keys[-1]] = value
        print(f"Override applied: {key} = {value}")
    return config


# =====================================================================
#   DataModule —— 调用 data_ps.get_ps_training_data / get_ps_validation_data
# =====================================================================
def create_datamodule(config):
    """构建 LightningDataModule。

    每个 batch 产出: (input, target_p, target_s, filename)
        - input:    (B, C, H, W)  总波场 = target_p + target_s
        - target_p: (B, C, H, W)  P 波场
        - target_s: (B, C, H, W)  S 波场
    """

    class PSSeparationDataModule(L.LightningDataModule):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.train_dataset = None
            self.val_datasets = []
            self.test_datasets = []

        # ---------------- helpers ----------------
        @staticmethod
        def _make_loader(dataset, ds_cfg, shuffle_default=False, seed=None):
            num_workers = ds_cfg.get('num_workers', 0)
            loader_kwargs = dict(
                batch_size=ds_cfg.get('batch_size', 1),
                num_workers=num_workers,
                pin_memory=ds_cfg.get('pin_memory', True),
                shuffle=ds_cfg.get('shuffle', shuffle_default),
                drop_last=ds_cfg.get('drop_last', shuffle_default),
                persistent_workers=ds_cfg.get('persistent_workers', False) and num_workers > 0,
            )
            if ds_cfg.get('sampling_weights_csv'):
                from rsnet.data.weighted_ps_sampling import make_weighted_sampler
                loader_kwargs['sampler'] = make_weighted_sampler(dataset, ds_cfg['sampling_weights_csv'], seed)
                loader_kwargs['shuffle'] = False
            if seed is not None and loader_kwargs['shuffle']:
                g = torch.Generator()
                g.manual_seed(seed)
                loader_kwargs['generator'] = g
            return DataLoader(dataset, **loader_kwargs)

        # ---------------- lightning hooks ----------------
        def setup(self, stage=None):
            ds_cfg = self.config['datasets']
            s_polarity = ds_cfg.get('s_polarity', 1)
            weak = ds_cfg.get('weak_filter', {})
            def normalize_and_filter(base, split):
                dataset = NormalizedDataset(base)
                if weak.get('enabled', False) and (split == 'train' or weak.get('filter_validation', True)):
                    dataset = WeakSampleFilteredDataset(dataset, weak.get('rms_threshold', 1e-3))
                    report = dataset.filter_report
                    rank_zero_info(f"{split}: kept {report['retained']}/{report['total']}; "
                                   f"excluded {report['excluded']} jointly weak samples")
                    # Report only inside the v2 experiment, never in source data.
                    if L.fabric.utilities.rank_zero.rank_zero_only.rank == 0:
                        directory = Path(self.config['path']['experiments_root']) / self.config['name']
                        directory.mkdir(parents=True, exist_ok=True)
                        (directory / f'{split}_filter.json').write_text(
                            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
                return dataset

            if stage in (None, 'fit'):
                train_cfg = ds_cfg['train']
                base_train = get_ps_training_data(
                    train_cfg['rgb_dir'], train_cfg.get('img_options', None), s_polarity=s_polarity)
                self.train_dataset = normalize_and_filter(base_train, 'train')

                base_vals = [get_ps_validation_data(v['rgb_dir'], s_polarity=s_polarity)
                             for v in ds_cfg['val_datasets']]
                self.val_datasets = [normalize_and_filter(ds, f'val_{i}') for i, ds in enumerate(base_vals)]

            if stage in (None, 'test'):
                # Use an explicit independent test split when supplied; legacy
                # configurations continue to use their validation datasets.
                test_cfgs = ds_cfg.get('test_datasets', ds_cfg['val_datasets'])
                self.test_datasets = [
                    normalize_and_filter(get_ps_validation_data(v['rgb_dir'], s_polarity=s_polarity), f'test_{i}')
                    for i, v in enumerate(test_cfgs)
                ]

        def train_dataloader(self):
            return self._make_loader(
                self.train_dataset,
                self.config['datasets']['train'],
                shuffle_default=True,
                seed=self.config.get('manual_seed'),
            )

        def val_dataloader(self):
            cfgs = self.config['datasets']['val_datasets']
            return [self._make_loader(ds, c, shuffle_default=False)
                    for ds, c in zip(self.val_datasets, cfgs)]

        def test_dataloader(self):
            cfgs = self.config['datasets'].get('test_datasets', self.config['datasets']['val_datasets'])
            return [self._make_loader(ds, c, shuffle_default=False)
                    for ds, c in zip(self.test_datasets, cfgs)]

    return PSSeparationDataModule(config)


# =====================================================================
#   Callbacks
# =====================================================================
def create_callbacks(config):
    from rsnet.utils.ps_training_callback import PSTrainingProgress
    from rsnet.utils.ema_v2_callback import EMAOptimizerStep
    callbacks = []
    checkpoint_config = config.get('checkpoint', {})
    monitor = checkpoint_config.get('monitor', None)        # 不配 monitor 就纯按 epoch 存
    mode = checkpoint_config.get('mode', 'max')
    save_top_k = checkpoint_config.get('save_top_k', -1)
    every_n_train_steps = checkpoint_config.get('every_n_train_steps', 1000)
    save_last = checkpoint_config.get('save_last', True)

    ckpt_kwargs = dict(
        dirpath=os.path.join(config['path']['experiments_root'], config['name'], 'checkpoints'),
        save_top_k=save_top_k,
        save_last=save_last,
        every_n_train_steps=every_n_train_steps,
        save_on_train_epoch_end=False,
        verbose=True,
    )

    if monitor:
        # 有 monitor 时才把 monitor / mode / 带指标的 filename 传进去
        ckpt_kwargs['monitor'] = monitor
        ckpt_kwargs['mode'] = mode
        ckpt_kwargs['filename'] = '{epoch}-{step}-{' + monitor + ':.4f}'
    else:
        # 没 monitor: filename 不要再插值 monitor, 否则 Lightning 会去 metrics 里找
        ckpt_kwargs['filename'] = 'step={step:09d}'
        ckpt_kwargs['auto_insert_metric_name'] = False

    callbacks.append(ModelCheckpoint(**ckpt_kwargs))
    if config['train'].get('ema', {}).get('enabled', False):
        callbacks.append(EMAOptimizerStep())
    callbacks.append(LearningRateMonitor(logging_interval='step'))
    progress = config.get('training_progress', {})
    callbacks.append(PSTrainingProgress(progress.get('print_every_n_steps', 10),
                                        progress.get('plot_every_n_steps', 1000)))
    return callbacks


# =====================================================================
#   Main
# =====================================================================
def main():
    args = parse_args()
    config = load_config(args.config)
    config = process_config_overrides(config, args)
    torch.set_num_threads(config.get('cpu_threads', 8))
    setup_random_seed(config['manual_seed'])

    exp_dir = os.path.join(config['path']['experiments_root'], config['name'])
    vis_dir = os.path.join(exp_dir, 'visualization')

    # ---- resume 检查点 ----
    resume_path = resolve_resume_checkpoint(config, args)
    if resume_path is not None:
        rank_zero_info(f'Resuming training from: {resume_path}')

    is_main_process = L.fabric.utilities.rank_zero.rank_zero_only.rank == 0
    if is_main_process:
        # 已有同名实验目录且不是续跑/测试 -> 按时间戳改名归档, 不覆盖历史结果
        if os.path.exists(exp_dir) and resume_path is None and args.test_only is None:
            os.rename(exp_dir, f"{exp_dir}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(exp_dir, exist_ok=True)
        os.makedirs(vis_dir, exist_ok=True)

    config['path']['visualization'] = vis_dir
    config['path']['log'] = os.path.join(exp_dir, 'logs')

    # ---- DataModule + Model ----
    datamodule = create_datamodule(config)
    model = build_model(config)

    # ---- Loggers ----
    logger_list = [TensorBoardLogger(
        save_dir=config['path']['log'],
        name=config['name'],
        default_hp_metric=False,
    )]
    wandb_config = config.get('logger', {}).get('wandb', {})
    if wandb_config.get('enable', False):
        logger_list.append(WandbLogger(
            name=config.get('name'),
            project=wandb_config.get('project', 'rsnet'),
            entity=wandb_config.get('entity', None),
            save_dir=exp_dir,
            log_model=wandb_config.get('log_model', False),
            tags=wandb_config.get('tags', None),
            notes=wandb_config.get('notes', None),
        ))

    callbacks = create_callbacks(config)

    # ---- Trainer ----
    trainer_kwargs = {
        'accelerator': config.get('accelerator', 'auto'),
        'devices': config.get('devices', 'auto'),
        'precision': config.get('precision', '32-true'),
        'logger': logger_list,
        'callbacks': callbacks,
        'log_every_n_steps': config.get('log_every_n_steps', 10),
        'enable_progress_bar': config['lightning'].get('enable_progress_bar', True),
        'max_epochs': config['lightning'].get('max_epochs', 100),
        'max_steps': config['lightning'].get('max_steps', -1),
        'limit_train_batches': config['lightning'].get('limit_train_batches', 1.0),
        'limit_val_batches': config['lightning'].get('limit_val_batches', 1.0),
        'val_check_interval': config.get('val_check_interval', 1.0),
        'gradient_clip_val': config['lightning'].get('gradient_clip_val', 0),
        'accumulate_grad_batches': config['lightning'].get('accumulate_grad_batches', 1),
        'deterministic': config['lightning'].get('deterministic', False),
    }

    if config['lightning'].get('strategy'):
        if config['lightning']['strategy'] == 'ddp_find_unused_parameters_true':
            trainer_kwargs['strategy'] = DDPStrategy(find_unused_parameters=True)
        else:
            trainer_kwargs['strategy'] = config['lightning']['strategy']

    if config['lightning'].get('profiler'):
        from lightning.pytorch.profilers import SimpleProfiler, AdvancedProfiler
        ptype = config['lightning']['profiler']
        if ptype == 'simple':
            trainer_kwargs['profiler'] = SimpleProfiler()
            print("Using Simple Profiler")
        elif ptype == 'advanced':
            trainer_kwargs['profiler'] = AdvancedProfiler()
            print("Using Advanced Profiler")

    trainer = L.Trainer(**trainer_kwargs)
    rank_zero_info(f"Configuration: {config}")

    # ---- Run ----
    if args.test_only is not None:
        trainer.test(model, datamodule=datamodule, ckpt_path=args.test_only)
    else:
        trainer.fit(model, datamodule=datamodule, ckpt_path=resume_path)
        if len(callbacks) > 0 and hasattr(callbacks[0], 'best_model_path'):
            best_model_path = callbacks[0].best_model_path
            if best_model_path:
                trainer.test(model, datamodule=datamodule, ckpt_path=best_model_path)
        if wandb_config.get('enable', False):
            import wandb
            wandb.finish()


if __name__ == '__main__':
    main()
