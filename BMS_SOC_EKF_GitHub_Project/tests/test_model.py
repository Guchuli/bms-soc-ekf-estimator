from __future__ import annotations

import numpy as np

from bms_soc.data import reference_ocv
from bms_soc.model import BatteryParameters, BatteryState, SecondOrderRCModel


def parameters() -> BatteryParameters:
    return BatteryParameters(50.0, 0.006, 0.004, 2400.0, 0.0025, 18000.0, 0.995)


def test_soc_decreases_on_discharge_and_is_bounded() -> None:
    model = SecondOrderRCModel(parameters())
    state = BatteryState(0.5)
    next_state = model.step(state, current_a=50.0, dt_s=1.0)
    assert 0.0 <= next_state.soc < state.soc <= 1.0

    state = BatteryState(0.001)
    for _ in range(1000):
        state = model.step(state, current_a=500.0, dt_s=1.0)
    assert state.soc == 0.0


def test_voltage_drops_with_discharge_current() -> None:
    model = SecondOrderRCModel(parameters())
    state = BatteryState(0.7)
    ocv = float(reference_ocv(state.soc))
    voltage_idle = model.terminal_voltage(state, 0.0, ocv)
    voltage_load = model.terminal_voltage(state, 40.0, ocv)
    assert voltage_load < voltage_idle


def test_ocv_curve_is_monotonic() -> None:
    soc = np.linspace(0.0, 1.0, 1001)
    voltage = reference_ocv(soc)
    assert np.all(np.diff(voltage) > 0.0)
