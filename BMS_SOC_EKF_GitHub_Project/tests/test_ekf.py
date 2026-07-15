from __future__ import annotations

import numpy as np

from bms_soc.data import reference_ocv
from bms_soc.ekf import SocEKF
from bms_soc.model import BatteryParameters, BatteryState, SecondOrderRCModel
from bms_soc.ocv import OCVModel


def test_ekf_converges_from_soc_initialization_error() -> None:
    rng = np.random.default_rng(7)
    parameters = BatteryParameters(50.0, 0.006, 0.004, 2400.0, 0.0025, 18000.0, 0.995)
    soc_grid = np.linspace(0.0, 1.0, 41)
    ocv_model = OCVModel(soc_grid, reference_ocv(soc_grid))
    model = SecondOrderRCModel(parameters)

    n = 1000
    current = 18.0 + 12.0 * np.sin(np.arange(n) / 30.0)
    true_state = BatteryState(0.82)
    voltage = np.empty(n)
    true_soc = np.empty(n)
    for k in range(n):
        true_soc[k] = true_state.soc
        voltage[k] = model.terminal_voltage(true_state, current[k], ocv_model.voltage(true_state.soc))
        voltage[k] += rng.normal(0.0, 0.004)
        true_state = model.step(true_state, current[k], 1.0)

    ekf = SocEKF(
        parameters,
        ocv_model,
        BatteryState(0.65),
        np.diag([0.15**2, 0.05**2, 0.05**2]),
        np.diag([1e-8, 2e-6, 2e-6]),
        0.008**2,
    )
    estimated = np.empty(n)
    for k in range(n):
        result = ekf.update(voltage[k], current[k])
        estimated[k] = result.state.soc
        ekf.predict(current[k], 1.0)

    final_error = abs(estimated[-1] - true_soc[-1])
    late_rmse = float(np.sqrt(np.mean((estimated[300:] - true_soc[300:]) ** 2)))
    assert final_error < 0.02
    assert late_rmse < 0.025
    assert np.all((estimated >= 0.0) & (estimated <= 1.0))
