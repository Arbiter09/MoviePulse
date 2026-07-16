"""Rating-prediction accuracy metrics."""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def improvement_pct(baseline_rmse: float, model_rmse: float) -> float:
    """Percentage reduction in RMSE relative to a baseline (positive = better)."""
    if baseline_rmse == 0:
        return 0.0
    return float((baseline_rmse - model_rmse) / baseline_rmse * 100.0)
