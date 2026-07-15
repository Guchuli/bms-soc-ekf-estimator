"""Offline parameter identification for the second-order RC model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .model import BatteryParameters, BatteryState, SecondOrderRCModel
from .ocv import OCVModel


@dataclass
class IdentificationResult:
    parameters: BatteryParameters
    voltage_rmse_v: float
    optimizer_cost: float
    optimizer_success: bool
    optimizer_message: str
    predicted_voltage_v: np.ndarray


def simulate_voltage(
    currents_a: np.ndarray,
    dt_s: float,
    initial_soc: float,
    parameters: BatteryParameters,
    ocv_model: OCVModel,
) -> np.ndarray:
    model = SecondOrderRCModel(parameters)
    state = BatteryState(initial_soc, 0.0, 0.0)
    prediction = np.empty_like(currents_a, dtype=float)
    for k, current in enumerate(currents_a):
        prediction[k] = model.terminal_voltage(state, float(current), ocv_model.voltage(state.soc))
        state = model.step(state, float(current), dt_s)
    return prediction


def _canonicalize(parameters: BatteryParameters) -> BatteryParameters:
    """Keep branch 1 as the faster RC branch for readable reports."""
    if parameters.tau1_s <= parameters.tau2_s:
        return parameters
    return BatteryParameters(
        capacity_ah=parameters.capacity_ah,
        r0_ohm=parameters.r0_ohm,
        r1_ohm=parameters.r2_ohm,
        c1_f=parameters.c2_f,
        r2_ohm=parameters.r1_ohm,
        c2_f=parameters.c1_f,
        coulombic_efficiency=parameters.coulombic_efficiency,
    )


def identify_parameters(
    time_s: np.ndarray,
    current_a: np.ndarray,
    voltage_v: np.ndarray,
    initial_soc: float,
    initial_guess: BatteryParameters,
    ocv_model: OCVModel,
    max_samples: int = 1600,
) -> IdentificationResult:
    """Identify R0/R1/C1/R2/C2 by bounded nonlinear least squares.

    Capacity, initial SOC and the OCV curve are assumed known. This is a compact
    engineering exercise rather than a production-grade HPPC calibration tool.
    """
    time_s = np.asarray(time_s, dtype=float)
    current_a = np.asarray(current_a, dtype=float)
    voltage_v = np.asarray(voltage_v, dtype=float)
    if min(time_s.size, current_a.size, voltage_v.size) < 20:
        raise ValueError("At least 20 samples are required for identification.")
    if not (time_s.size == current_a.size == voltage_v.size):
        raise ValueError("time/current/voltage lengths must match.")
    dt_s = float(np.median(np.diff(time_s)))
    if dt_s <= 0.0:
        raise ValueError("time_s must be strictly increasing.")

    stride = max(1, int(np.ceil(time_s.size / max_samples)))
    fit_current = current_a[::stride]
    fit_voltage = voltage_v[::stride]
    fit_dt = dt_s * stride

    initial_vector = np.log(
        [
            initial_guess.r0_ohm,
            initial_guess.r1_ohm,
            initial_guess.c1_f,
            initial_guess.r2_ohm,
            initial_guess.c2_f,
        ]
    )
    lower = np.log([2e-4, 2e-4, 100.0, 2e-4, 500.0])
    upper = np.log([0.03, 0.03, 2e5, 0.03, 8e5])

    def unpack(log_values: np.ndarray) -> BatteryParameters:
        r0, r1, c1, r2, c2 = np.exp(log_values)
        return BatteryParameters(
            capacity_ah=initial_guess.capacity_ah,
            r0_ohm=float(r0),
            r1_ohm=float(r1),
            c1_f=float(c1),
            r2_ohm=float(r2),
            c2_f=float(c2),
            coulombic_efficiency=initial_guess.coulombic_efficiency,
        )

    def residual(log_values: np.ndarray) -> np.ndarray:
        prediction = simulate_voltage(fit_current, fit_dt, initial_soc, unpack(log_values), ocv_model)
        return prediction - fit_voltage

    result = least_squares(
        residual,
        initial_vector,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.004,
        x_scale="jac",
        max_nfev=180,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    parameters = _canonicalize(unpack(result.x))
    full_prediction = simulate_voltage(current_a, dt_s, initial_soc, parameters, ocv_model)
    rmse = float(np.sqrt(np.mean((full_prediction - voltage_v) ** 2)))
    return IdentificationResult(
        parameters=parameters,
        voltage_rmse_v=rmse,
        optimizer_cost=float(result.cost),
        optimizer_success=bool(result.success),
        optimizer_message=str(result.message),
        predicted_voltage_v=full_prediction,
    )
