"""Run one heavy command at a time across all three CEO_farm projects.

The Mac has 8 GB of RAM and the projects share one conda env, so model loads,
smoke training, slow tests and pip installs wait their turn here:

    python scripts/heavy.py pytest -m slow
    python scripts/heavy.py pip install somepackage
"""
import subprocess
import sys
from pathlib import Path

LOCK = Path.home() / ".ceo_stim_heavy.lock"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = [sys.executable, "-m", *sys.argv[1:]] if sys.argv[1] in {"pytest", "pip"} else sys.argv[1:]
    with LOCK.open("w") as handle:
        try:
            import fcntl
        except ImportError:  # Windows: the training box runs one project at a time
            pass
        else:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("heavy.py: another project is busy, waiting...", flush=True)
                fcntl.flock(handle, fcntl.LOCK_EX)
        return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
