"""Run the frozen Experiment 03 pipeline with the 200 Hz / 20 ms protocol."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import runpy
import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = CODE_DIR
WORKSPACE_ROOT = CODE_DIR.parents[1]
BASE_SCRIPT = CODE_DIR / "shared_runner.py"
COMPACT_PLOT = CODE_DIR / "plot_compact_results.py"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    results_dir = WORKSPACE_ROOT / "results/02_event_sparsity"
    base_code_dir = str(BASE_SCRIPT.parent)
    if base_code_dir not in sys.path:
        sys.path.insert(0, base_code_dir)
    sys.argv = [
        str(BASE_SCRIPT),
        "--config",
        str(WORKSPACE_ROOT / "configs/loudspeaker/event_sparsity.json"),
        "--results",
        str(results_dir),
    ]
    runpy.run_path(str(BASE_SCRIPT), run_name="__main__")

    figures = results_dir / "figures"
    for stem in (
        "Fig_exp03_300hz_sparsity_time",
        "Fig_exp03_300hz_sparsity_spectrum",
    ):
        for suffix in ("pdf", "png"):
            temporary = figures / f"{stem}.{suffix}"
            if temporary.exists():
                temporary.unlink()

    spec = importlib.util.spec_from_file_location(
        "exp03_200hz_plot_compact_results", COMPACT_PLOT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load plotting module: {COMPACT_PLOT}")
    plotting = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plotting)
    plotting.make_plots(results_dir)

    manifest_path = results_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for source in (Path(__file__).resolve(), COMPACT_PLOT):
        manifest["source_sha256"][str(source.relative_to(WORKSPACE_ROOT))] = sha256_file(source)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
