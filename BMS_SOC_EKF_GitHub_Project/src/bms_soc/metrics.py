"""Evaluation metrics for SOC estimation."""

from __future__ import annotations

import numpy as np


def compute_soc_metrics(true_soc: np.ndarray, estimated_soc: np.ndarray) -> dict[str, float]:
    true_soc = np.asarray(true_soc, dtype=float)
    estimated_soc = np.asarray(estimated_soc, dtype=float)
    if true_soc.shape != estimated_soc.shape:
        raise ValueError("true_soc and estimated_soc must have the same shape.")
    error = estimated_soc - true_soc
    abs_error = np.abs(error)
    return {
        "rmse_soc": float(np.sqrt(np.mean(error**2))),
        "rmse_percent": float(100.0 * np.sqrt(np.mean(error**2))),
        "mae_soc": float(np.mean(abs_error)),
        "mae_percent": float(100.0 * np.mean(abs_error)),
        "max_abs_error_soc": float(np.max(abs_error)),
        "max_abs_error_percent": float(100.0 * np.max(abs_error)),
        "final_error_soc": float(error[-1]),
        "final_error_percent": float(100.0 * error[-1]),
        "within_3_percent_ratio": float(np.mean(abs_error <= 0.03)),
        "within_5_percent_ratio": float(np.mean(abs_error <= 0.05)),
    }
