"""Portable paper workflow. Provision scientific dependencies before execution."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROOT = ROOT if (ROOT / "src").is_dir() else ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    if "worker" in sys.argv and "mixture_learning" in sys.argv:
        numerical = {
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        if any(os.environ.get(key) != value for key, value in numerical.items()):
            os.execve(
                sys.executable, [sys.executable, *sys.argv], {**os.environ, **numerical}
            )
    from msol.paper_workflow.cli import main as run

    run()


if __name__ == "__main__":
    main()
