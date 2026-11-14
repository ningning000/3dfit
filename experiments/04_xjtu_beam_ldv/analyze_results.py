"""Independent credibility checks for completed Experiment 04 results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    samples = pd.read_csv(args.results / "per_sample_results.csv")
    methods = pd.read_csv(args.results / "sample_method_results.csv")
    frequency_winners = (
        methods.loc[methods.groupby("sample_id")["frequency_absolute_error_hz"].idxmin(), "method"]
        .value_counts().to_dict()
    )
    decay_winners = (
        methods.loc[methods.groupby("sample_id")["decay_absolute_error_per_s"].idxmin(), "method"]
        .value_counts().to_dict()
    )
    lower, upper = 1.0, 100.0
    boundary = methods[
        np.isclose(methods["estimated_frequency_hz"], lower, atol=1e-6)
        | np.isclose(methods["estimated_frequency_hz"], upper, atol=1e-6)
    ][["sample_id", "method", "estimated_frequency_hz"]]
    checks = {
        "frequency_winner_counts": {key: int(value) for key, value in frequency_winners.items()},
        "decay_winner_counts": {key: int(value) for key, value in decay_winners.items()},
        "frequency_boundary_estimate_count": int(len(boundary)),
        "frequency_boundary_estimates": boundary.to_dict(orient="records"),
        "ldv_decay_fit_r_squared_below_0_8": int((samples["ldv_decay_fit_r_squared"] < 0.8).sum()),
        "ldv_decay_fit_r_squared_below_0_9": int((samples["ldv_decay_fit_r_squared"] < 0.9).sum()),
        "ldv_decay_fit_r_squared_median": float(samples["ldv_decay_fit_r_squared"].median()),
        "3dfit_polarity_disagreement_vs_frequency_error_correlation": float(
            samples["3dfit_polarity_frequency_disagreement_hz"].corr(samples["3dfit_frequency_error_hz"])
        ),
        "3dfit_frequency_error_hz_by_set": {
            f"{condition}_set{int(set_number)}": float(part["3dfit_frequency_error_hz"].mean())
            for (condition, set_number), part in samples.groupby(["condition", "set_number"])
        },
        "3dfit_decay_error_per_s_by_set": {
            f"{condition}_set{int(set_number)}": float(part["3dfit_decay_error_per_s"].mean())
            for (condition, set_number), part in samples.groupby(["condition", "set_number"])
        },
    }
    (args.results / "credibility_checks.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
