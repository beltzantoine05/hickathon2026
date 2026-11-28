"""Metric registry. Predictions are values (regression) or probabilities (classification)."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as M

from . import config as C


def _labels(p: np.ndarray, task: str) -> np.ndarray:
    if task == "binary":
        return (p >= 0.5).astype(int)
    if task == "multiclass":
        return p.argmax(1)
    return p


def ccc(y: np.ndarray, p: np.ndarray) -> float:
    """Lin's concordance correlation coefficient: 2 cov / (var_y + var_p + (mean_y - mean_p)^2).

    Equals the Pearson correlation times a bias factor, so it also penalizes wrong mean and scale.
    """
    y, p = np.asarray(y, dtype="float64"), np.asarray(p, dtype="float64")
    cov = ((y - y.mean()) * (p - p.mean())).mean()
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))


# name -> (function(y, pred, task), greater_is_better)
METRICS = {
    "ccc": (lambda y, p, t: ccc(y, p), True),
    "rmse": (lambda y, p, t: float(np.sqrt(M.mean_squared_error(y, p))), False),
    "mse": (lambda y, p, t: M.mean_squared_error(y, p), False),
    "mae": (lambda y, p, t: M.mean_absolute_error(y, p), False),
    "r2": (lambda y, p, t: M.r2_score(y, p), True),
    "mape": (lambda y, p, t: M.mean_absolute_percentage_error(y, p), False),
    "rmsle": (lambda y, p, t: float(np.sqrt(M.mean_squared_log_error(y, np.clip(p, 0, None)))), False),
    "accuracy": (lambda y, p, t: M.accuracy_score(y, _labels(p, t)), True),
    "balanced_accuracy": (lambda y, p, t: M.balanced_accuracy_score(y, _labels(p, t)), True),
    "f1": (lambda y, p, t: M.f1_score(y, _labels(p, t)), True),
    "f1_macro": (lambda y, p, t: M.f1_score(y, _labels(p, t), average="macro"), True),
    "f1_weighted": (lambda y, p, t: M.f1_score(y, _labels(p, t), average="weighted"), True),
    "auc": (lambda y, p, t: M.roc_auc_score(y, p, multi_class="ovr") if t == "multiclass"
            else M.roc_auc_score(y, p), True),
    "logloss": (lambda y, p, t: M.log_loss(y, p), False),
}


def score(y, pred, metric: str | None = None, task: str | None = None) -> float:
    fn, _ = METRICS[metric or C.METRIC]
    return float(fn(np.asarray(y), np.asarray(pred), task or C.TASK))


def greater_is_better(metric: str | None = None) -> bool:
    return METRICS[metric or C.METRIC][1]
