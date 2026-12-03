"""Run all five evaluations using the current Python interpreter."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    for name in ['safety', 'bootstrap', 'calibration', 'subgroups', 'robustness']:
        print(f'\n=== {name} ===', flush=True)
        subprocess.run([sys.executable, str(folder / f'{name}.py')], check=True)
