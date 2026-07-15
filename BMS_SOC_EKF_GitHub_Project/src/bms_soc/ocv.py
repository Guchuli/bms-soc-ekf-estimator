"""OCV-SOC lookup and derivative utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass
class OCVModel:
    soc_grid: np.ndarray
    ocv_grid_v: np.ndarray

    def __post_init__(self) -> None:
        self.soc_grid = np.asarray(self.soc_grid, dtype=float)
        self.ocv_grid_v = np.asarray(self.ocv_grid_v, dtype=float)
        if self.soc_grid.ndim != 1 or self.ocv_grid_v.ndim != 1:
            raise ValueError("OCV table must be one-dimensional.")
        if self.soc_grid.size < 4 or self.soc_grid.size != self.ocv_grid_v.size:
            raise ValueError("OCV table must contain at least four paired points.")
        if np.any(np.diff(self.soc_grid) <= 0.0):
            raise ValueError("SOC grid must be strictly increasing.")
        if self.soc_grid[0] > 0.0 or self.soc_grid[-1] < 1.0:
            raise ValueError("SOC grid must cover [0, 1].")
        if np.any(np.diff(self.ocv_grid_v) < -1e-6):
            raise ValueError("OCV table must be non-decreasing for this demo.")
        self._interpolator = PchipInterpolator(self.soc_grid, self.ocv_grid_v, extrapolate=True)
        self._derivative = self._interpolator.derivative()

    @classmethod
    def from_csv(cls, path: str | Path) -> "OCVModel":
        table = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
        required = {"soc", "ocv"}
        if not required.issubset(table.dtype.names or ()):
            raise ValueError(f"{path} must contain columns: soc, ocv")
        return cls(np.asarray(table["soc"]), np.asarray(table["ocv"]))

    def voltage(self, soc: float | np.ndarray) -> float | np.ndarray:
        clipped = np.clip(soc, 0.0, 1.0)
        value = self._interpolator(clipped)
        return float(value) if np.ndim(value) == 0 else np.asarray(value)

    def derivative(self, soc: float | np.ndarray) -> float | np.ndarray:
        clipped = np.clip(soc, 0.0, 1.0)
        value = self._derivative(clipped)
        value = np.maximum(value, 1e-5)
        return float(value) if np.ndim(value) == 0 else np.asarray(value)
