"""Run the independent up/down experiment; train.py remains the P/S entry."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
if '--config' not in sys.argv:
    sys.argv.extend(['--config', str(ROOT / 'options/train_updown_rsnet.yml')])

if __name__ == '__main__':
    from rsnet.tools.train_updown import main
    main()
