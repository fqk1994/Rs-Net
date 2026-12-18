"""Launch isolated RSNet P/S training from any working directory."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
if '--config' not in sys.argv:
    sys.argv.extend(['--config', str(ROOT / 'options/train_ps_rsnet.yml')])

if __name__ == '__main__':
    from rsnet.tools.train_ps import main
    main()
