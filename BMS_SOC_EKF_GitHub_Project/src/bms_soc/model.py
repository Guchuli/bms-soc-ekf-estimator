"""Second-order RC equivalent-circuit battery model."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite

import numpy as np


@dataclass(frozen=True)
class BatteryParameters:
    """Electrical and capacity parameters for a second-order RC cell model."""

    capacity_ah: float
    r0_ohm: float
    r1_ohm: float
    c1_f: float
    r2_ohm: float
    c2_f: float
    coulombic_efficiency: float = 1.0

    def validate(self) -> None:
        values = (
            self.capacity_ah,
            self.r0_ohm,
            self.r1_ohm,
            self.c1_f,
            self.r2_ohm,
            self.c2_f,
            self.coulombic_efficiency,
        )
        if not all(isfinite(v) for v in values):
            raise ValueError("Battery parameters must be finite.")
        if self.capacity_ah <= 0.0:
            raise ValueError("capacity_ah must be positive.")
        if min(self.r0_ohm, self.r1_ohm, self.c1_f, self.r2_ohm, self.c2_f) <= 0.0:
            raise ValueError("All R/C parameters must be positive.")
        if not 0.0 < self.coulombic_efficiency <= 1.0:
            raise ValueError("coulombic_efficiency must be in (0, 1].")

    @property
    def tau1_s(self) -> float:
        return self.r1_ohm * self.c1_f

    @property
    def tau2_s(self) -> float:
        return self.r2_ohm * self.c2_f

    def discrete_factors(self, dt_s: float) -> tuple[float, float]:
        if dt_s <= 0.0 or not isfinite(dt_s):
            raise ValueError("dt_s must be finite and positive.")
        return exp(-dt_s / self.tau1_s), exp(-dt_s / self.tau2_s)

    def to_dict(self) -> dict[str, float]:
        return {
            "capacity_ah": self.capacity_ah,
            "r0_ohm": self.r0_ohm,
            "r1_ohm": self.r1_ohm,
            "c1_f": self.c1_f,
            "r2_ohm": self.r2_ohm,
            "c2_f": self.c2_f,
            "tau1_s": self.tau1_s,
            "tau2_s": self.tau2_s,
            "coulombic_efficiency": self.coulombic_efficiency,
        }


@dataclass
class BatteryState:
    """Internal model state. SOC is normalized to [0, 1]."""

    soc: float
    v1_v: float = 0.0
    v2_v: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.soc, self.v1_v, self.v2_v], dtype=float)

    @classmethod
    def from_array(cls, values: np.ndarray) -> "BatteryState":
        arr = np.asarray(values, dtype=float).reshape(3)
        return cls(float(arr[0]), float(arr[1]), float(arr[2]))


class SecondOrderRCModel:
    """Discrete second-order Thevenin model.

    Sign convention: positive current means discharge, negative means charge.
    """

    def __init__(self, parameters: BatteryParameters):
        parameters.validate()
        self.parameters = parameters

    def transition_matrix(self, dt_s: float) -> np.ndarray:
        a1, a2 = self.parameters.discrete_factors(dt_s)
        return np.diag([1.0, a1, a2])

    def step(self, state: BatteryState, current_a: float, dt_s: float) -> BatteryState:
        p = self.parameters
        a1, a2 = p.discrete_factors(dt_s)
        soc_next = state.soc - (
            p.coulombic_efficiency * current_a * dt_s / (3600.0 * p.capacity_ah)
        )
        v1_next = a1 * state.v1_v + p.r1_ohm * (1.0 - a1) * current_a
        v2_next = a2 * state.v2_v + p.r2_ohm * (1.0 - a2) * current_a
        return BatteryState(float(np.clip(soc_next, 0.0, 1.0)), v1_next, v2_next)

    def terminal_voltage(self, state: BatteryState, current_a: float, ocv_v: float) -> float:
        p = self.parameters
        return float(ocv_v - p.r0_ohm * current_a - state.v1_v - state.v2_v)
