"""Extended Kalman filter for SOC and polarization-voltage estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import BatteryParameters, BatteryState, SecondOrderRCModel
from .ocv import OCVModel


@dataclass
class EKFStepResult:
    state: BatteryState
    predicted_voltage_v: float
    innovation_v: float
    innovation_variance: float


class SocEKF:
    """Three-state EKF: [SOC, U1, U2]."""

    def __init__(
        self,
        parameters: BatteryParameters,
        ocv_model: OCVModel,
        initial_state: BatteryState,
        initial_covariance: np.ndarray,
        process_noise: np.ndarray,
        voltage_noise_variance: float,
    ) -> None:
        parameters.validate()
        self.model = SecondOrderRCModel(parameters)
        self.ocv_model = ocv_model
        self.x = initial_state.as_array()
        self.x[0] = np.clip(self.x[0], 0.0, 1.0)
        self.P = self._as_symmetric_3x3(initial_covariance, "initial_covariance")
        self.Q = self._as_symmetric_3x3(process_noise, "process_noise")
        if voltage_noise_variance <= 0.0:
            raise ValueError("voltage_noise_variance must be positive.")
        self.R = float(voltage_noise_variance)

    @staticmethod
    def _as_symmetric_3x3(matrix: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(matrix, dtype=float)
        if arr.shape != (3, 3):
            raise ValueError(f"{name} must have shape (3, 3).")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values.")
        arr = 0.5 * (arr + arr.T)
        if np.min(np.linalg.eigvalsh(arr)) < -1e-12:
            raise ValueError(f"{name} must be positive semi-definite.")
        return arr.copy()

    @property
    def state(self) -> BatteryState:
        return BatteryState.from_array(self.x)

    def update(self, voltage_v: float, current_a: float) -> EKFStepResult:
        p = self.model.parameters
        soc, v1, v2 = self.x
        predicted_voltage = self.ocv_model.voltage(soc) - p.r0_ohm * current_a - v1 - v2
        H = np.array([[self.ocv_model.derivative(soc), -1.0, -1.0]], dtype=float)
        innovation = float(voltage_v - predicted_voltage)
        innovation_variance = float((H @ self.P @ H.T)[0, 0] + self.R)
        if innovation_variance <= 0.0 or not np.isfinite(innovation_variance):
            raise FloatingPointError("Invalid EKF innovation variance.")

        K = (self.P @ H.T) / innovation_variance
        self.x = self.x + K[:, 0] * innovation
        self.x[0] = np.clip(self.x[0], 0.0, 1.0)

        identity = np.eye(3)
        joseph = identity - K @ H
        self.P = joseph @ self.P @ joseph.T + K * self.R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        return EKFStepResult(self.state, float(predicted_voltage), innovation, innovation_variance)

    def predict(self, current_a: float, dt_s: float) -> BatteryState:
        current_state = BatteryState.from_array(self.x)
        predicted = self.model.step(current_state, current_a, dt_s)
        F = self.model.transition_matrix(dt_s)
        self.x = predicted.as_array()
        self.P = F @ self.P @ F.T + self.Q
        self.P = 0.5 * (self.P + self.P.T)
        return predicted

    def step(self, voltage_v: float, current_a: float, dt_s: float) -> EKFStepResult:
        """Update at the current sample, then predict to the next sample."""
        result = self.update(voltage_v, current_a)
        self.predict(current_a, dt_s)
        return result
