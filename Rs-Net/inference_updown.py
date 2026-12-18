"""Upgoing/downgoing SEG-Y wavefield separation inference (overlapping Hann-blended patches)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Default settings (override via CLI flags, e.g., --input_sgy, --ckpt, --output_dir)
CONFIG = ROOT / 'options/train_updown_rsnet.yml'
CHECKPOINT = None  # Or Path('./checkpoints/updown_last.ckpt')
INPUT_SGY = Path('./data/sample_updown.sgy')
OUTPUT_DIR = Path('./outputs/updown')
PATCH_SIZE = 1024
OVERLAP = 512
BATCH_SIZE = 4
DEVICE = 'auto'
SUFFIX = 'rsnet_updown'


def default_arguments():
    arguments = ['--config', str(CONFIG), '--input_sgy', str(INPUT_SGY),
                 '--output_dir', str(OUTPUT_DIR), '--patch_size', str(PATCH_SIZE),
                 '--overlap', str(OVERLAP), '--batch_size', str(BATCH_SIZE),
                 '--device', DEVICE, '--suffix', SUFFIX]
    if CHECKPOINT is not None:
        arguments.extend(['--ckpt', str(CHECKPOINT)])
    return arguments


if __name__ == '__main__':
    from rsnet.tools.inference_updown_sgy import main
    main(default_arguments() + sys.argv[1:])
