from __future__ import annotations

import numpy as np

from bms_soc.data import reference_ocv
from bms_soc.identification import identify_parameters, simulate_voltage
from bms_soc.model import BatteryParameters
from bms_soc.ocv import OCVModel


def test_identification_fits_voltage() -> None:
    true = BatteryParameters(50.0, 0.006, 0.004, 2400.0, 0.0025, 18000.0, 0.995)
    guess = BatteryParameters(50.0, 0.009, 0.006, 1800.0, 0.004, 12000.0, 0.995)
    soc_grid = np.linspace(0.0, 1.0, 41)
    ocv_model = OCVModel(soc_grid, reference_ocv(soc_grid))
    current = np.tile(np.r_[np.zeros(30), np.full(15, 45.0), np.zeros(40), np.full(10, -15.0)], 5)
    time = np.arange(current.size, dtype=float)
    voltage = simulate_voltage(current, 1.0, 0.9, true, ocv_model)
    voltage += np.random.default_rng(1).normal(0.0, 0.0015, size=voltage.size)
    result = identify_parameters(time, current, voltage, 0.9, guess, ocv_model, max_samples=1000)
    assert result.optimizer_success
    assert result.voltage_rmse_v < 0.004
    assert abs(result.parameters.r0_ohm - true.r0_ohm) < 0.002
