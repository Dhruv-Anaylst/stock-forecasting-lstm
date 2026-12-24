"""Point metrics and prequential, horizon-specific error bands."""

import math
import numpy as np


def calculate_metrics(y_true, y_pred):
    y, p = map(lambda a: np.asarray(a, dtype=float), (y_true, y_pred))
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not np.isfinite([y, p]).all():
        raise ValueError("Expected equal nonempty finite vectors")
    residual = y - p
    sst = np.sum((y - y.mean()) ** 2)
    return {
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "MAE": float(np.mean(abs(residual))),
        "MAPE": float(np.mean(abs(residual / y)) * 100) if np.all(y != 0) else None,
        "R2": float(1 - np.sum(residual**2) / sst) if sst > 0 else None,
    }


def previous_radius(past, level=0.8, minimum=10):
    """Order statistic on errors from earlier, fully observed blocks only."""
    if not 0 < level < 1 or minimum < 1:
        raise ValueError("Invalid interval settings")
    rank = math.ceil((len(past) + 1) * level)
    if len(past) < minimum or rank > len(past):
        return None
    return float(np.partition(np.abs(past), rank - 1)[rank - 1])
