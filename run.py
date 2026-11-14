"""Convenience launcher for the five revised-paper experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "experimental-design": REPO_ROOT / "experiments/00_experimental_design/plot_xjtu_roi.py",
    "temporal-window": REPO_ROOT / "experiments/01_temporal_window/run_experiment.py",
    "event-sparsity": REPO_ROOT / "experiments/02_event_sparsity/run_experiment.py",
    "frequency-initialization": REPO_ROOT / "experiments/03_frequency_initialization/run_profile_multistart_capture_range.py",
    "xjtu-beam": REPO_ROOT / "experiments/04_xjtu_beam_ldv/run_experiment.py",
    "runtime": REPO_ROOT / "experiments/05_runtime/run_experiment.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one reproducible 3DFIT paper experiment."
    )
    parser.add_argument("experiment", nargs="?", choices=sorted(EXPERIMENTS))
    parser.add_argument("--list", action="store_true", help="list experiment names")
    parser.add_argument(
        "arguments", nargs=argparse.REMAINDER,
        help="additional arguments forwarded to the selected experiment",
    )
    args = parser.parse_args()

    if args.list:
        for name in EXPERIMENTS:
            print(name)
        return
    if args.experiment is None:
        parser.error("choose an experiment or use --list")

    command = [sys.executable, str(EXPERIMENTS[args.experiment]), *args.arguments]
    subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
