"""Synthetic OCV, HPPC-like and dynamic-cycle data generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .model import BatteryParameters, BatteryState, SecondOrderRCModel
from .ocv import OCVModel


def reference_ocv(soc: np.ndarray | float) -> np.ndarray | float:
    """Smooth monotonic Li-ion-like OCV curve used only for demo data."""
    s = np.asarray(soc, dtype=float)
    value = (
        3.02
        + 1.08 * s
        + 0.055 * np.tanh((s - 0.10) * 18.0)
        - 0.020 * np.tanh((s - 0.88) * 20.0)
        + 0.018 * np.sin(np.pi * s)
    )
    if np.ndim(value) == 0:
        return float(value)
    return value


def _save_csv(path: Path, columns: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns)
    matrix = np.column_stack([np.asarray(columns[name]) for name in names])
    np.savetxt(path, matrix, delimiter=",", header=",".join(names), comments="", fmt="%.10g")


def generate_ocv_table(path: Path) -> OCVModel:
    soc = np.linspace(0.0, 1.0, 41)
    ocv = reference_ocv(soc)
    _save_csv(path, {"soc": soc, "ocv": ocv})
    return OCVModel(soc, ocv)


def _simulate(
    currents: np.ndarray,
    dt_s: float,
    initial_soc: float,
    parameters: BatteryParameters,
    ocv_model: OCVModel,
    voltage_noise_std_v: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    model = SecondOrderRCModel(parameters)
    state = BatteryState(initial_soc, 0.0, 0.0)
    n = currents.size
    soc = np.empty(n)
    v1 = np.empty(n)
    v2 = np.empty(n)
    voltage_clean = np.empty(n)
    for k, current in enumerate(currents):
        soc[k], v1[k], v2[k] = state.soc, state.v1_v, state.v2_v
        voltage_clean[k] = model.terminal_voltage(state, float(current), ocv_model.voltage(state.soc))
        state = model.step(state, float(current), dt_s)
    voltage = voltage_clean + rng.normal(0.0, voltage_noise_std_v, size=n)
    return {
        "time_s": np.arange(n, dtype=float) * dt_s,
        "current_a": currents,
        "voltage_v": voltage,
        "voltage_clean_v": voltage_clean,
        "true_soc": soc,
        "true_v1_v": v1,
        "true_v2_v": v2,
    }


def generate_hppc_data(
    path: Path,
    parameters: BatteryParameters,
    ocv_model: OCVModel,
    dt_s: float,
    rng: np.random.Generator,
) -> None:
    """Generate an HPPC-style pulse/rest profile with several current levels."""
    segments: list[tuple[int, float]] = []
    pulse_levels = [25.0, 50.0, 75.0, 40.0, 65.0, 30.0]
    for level in pulse_levels:
        segments.extend(
            [
                (50, 0.0),
                (12, level),
                (45, 0.0),
                (8, -0.35 * level),
                (35, 0.0),
                (70, 14.0),
            ]
        )
    currents = np.concatenate([np.full(length, current) for length, current in segments])
    currents += rng.normal(0.0, 0.05, size=currents.size)
    data = _simulate(currents, dt_s, 0.92, parameters, ocv_model, 0.0025, rng)
    _save_csv(path, data)


def generate_dynamic_cycle(
    path: Path,
    parameters: BatteryParameters,
    ocv_model: OCVModel,
    dt_s: float,
    rng: np.random.Generator,
) -> None:
    """Generate a repeatable mixed drive/regen current cycle."""
    n = 2400
    t = np.arange(n, dtype=float) * dt_s
    current = 12.0 + 10.0 * np.sin(2.0 * np.pi * t / 180.0) + 7.0 * np.sin(2.0 * np.pi * t / 43.0)
    current += 5.0 * np.sign(np.sin(2.0 * np.pi * t / 70.0))
    for start in range(80, n, 210):
        current[start : start + 18] += 45.0
    for start in range(150, n, 260):
        current[start : start + 14] -= 35.0
    current += rng.normal(0.0, 0.8, size=n)
    current = np.clip(current, -45.0, 85.0)
    data = _simulate(current, dt_s, 0.82, parameters, ocv_model, 0.006, rng)
    _save_csv(path, data)


def generate_demo_dataset(
    data_dir: Path,
    parameters: BatteryParameters,
    dt_s: float,
    seed: int,
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ocv_model = generate_ocv_table(data_dir / "ocv_soc.csv")
    generate_hppc_data(data_dir / "hppc_data.csv", parameters, ocv_model, dt_s, rng)
    generate_dynamic_cycle(data_dir / "dynamic_cycle.csv", parameters, ocv_model, dt_s, rng)
