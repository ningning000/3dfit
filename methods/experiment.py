"""Uniform facade for running GPE, ECT, and 3DFIT on one event record."""

from __future__ import annotations

from typing import Any

import numpy as np

from .common import FrozenMethodConfig
from .ect import ECTEstimator
from .gpe import GPEEstimator
from .three_dfit import ThreeDFITEstimator


class ThreeMethodExperiment:
    """Construct all estimators from one immutable experimental configuration."""

    def __init__(self, config: FrozenMethodConfig | None = None) -> None:
        self.config = config or FrozenMethodConfig()
        self.gpe = GPEEstimator(self.config)
        self.ect = ECTEstimator(self.config)
        self.three_dfit = ThreeDFITEstimator(self.config)

    def run_gpe(self, raw: np.ndarray, reference_us: int, target_hz: float) -> dict[str, Any]:
        return self.gpe.run(raw, reference_us, target_hz)

    def run_ect(self, raw: np.ndarray, reference_us: int, target_hz: float) -> dict[str, Any]:
        return self.ect.run(raw, reference_us, target_hz)

    def run_3dfit(self, raw: np.ndarray, reference_us: int, target_hz: float) -> dict[str, Any]:
        return self.three_dfit.run(raw, reference_us, target_hz)

