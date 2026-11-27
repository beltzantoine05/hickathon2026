"""Optuna tuning on a subsample with a single holdout — fast enough for a hackathon."""
from __future__ import annotations

import json

import numpy as np
import optuna
from sklearn.model_selection import train_test_split

from . import config as C
from .metrics import greater_is_better, score
from .models import Model


def _space(name: str, t: optuna.Trial) -> dict:
    if name == "lgbm":
        return dict(learning_rate=0.05,
                    num_leaves=t.suggest_int("num_leaves", 15, 512, log=True),
                    min_child_samples=t.suggest_int("min_child_samples", 5, 500, log=True),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 50, log=True),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                    max_bin=t.suggest_categorical("max_bin", [63, 127, 255]))
    if name == "xgb":
        return dict(learning_rate=0.05,
                    max_depth=t.suggest_int("max_depth", 3, 12),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 100, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 50, log=True),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                    gamma=t.suggest_float("gamma", 0.0, 5.0))
    if name == "cat":
        return dict(learning_rate=0.08,
                    depth=t.suggest_int("depth", 4, 10),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 30, log=True),
                    random_strength=t.suggest_float("random_strength", 0.0, 5.0),
                    bagging_temperature=t.suggest_float("bagging_temperature", 0.0, 1.0))
    raise ValueError(f"no search space for {name}")


def tune(name: str, X, y, n_trials: int = 40, frac: float = 0.2, timeout: int | None = None) -> dict:
    """Search on `frac` of the rows; best params (learning rate excluded) saved to artifacts/params/."""
    y = np.asarray(y)
    rng = np.random.default_rng(C.SEED)
    idx = rng.choice(len(X), size=max(int(len(X) * frac), min(len(X), 2000)), replace=False)
    Xs, ys = X.iloc[idx], y[idx]
    strat = ys if C.TASK != "regression" else None
    Xtr, Xva, ytr, yva = train_test_split(Xs, ys, test_size=0.2, random_state=C.SEED, stratify=strat)

    def objective(t):
        m = Model(name, params=_space(name, t)).fit(Xtr, ytr, Xva, yva)
        return score(yva, m.predict(Xva))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize" if greater_is_better() else "minimize",
                                sampler=optuna.samplers.TPESampler(seed=C.SEED))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    out = C.ART_DIR / "params"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(study.best_params, indent=2))
    print(f"==> best holdout {C.METRIC} = {study.best_value:.5f} after {len(study.trials)} trials")
    print(json.dumps(study.best_params, indent=2))
    return study.best_params
