"""Cross-validation with fixed folds, OOF/test persistence and an experiment log."""
from __future__ import annotations

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from . import config as C
from .metrics import score
from .models import Model


def fold_ids(X: pd.DataFrame, y: np.ndarray, groups=None) -> np.ndarray:
    """Fold index per row, cached so every experiment uses the SAME folds (required for blending)."""
    path = C.ART_DIR / "folds" / f"folds_{len(X)}_{C.CV}_{C.N_FOLDS}_{C.SEED}.npy"
    if path.exists():
        return np.load(path)
    if C.CV == "group":
        split = GroupKFold(C.N_FOLDS).split(X, y, groups)
    elif C.CV == "stratified":
        strat = y if C.TASK != "regression" else pd.qcut(pd.Series(y).rank(method="first"), 10, labels=False)
        split = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(X, strat)
    else:
        split = KFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(X)
    folds = np.full(len(X), -1, dtype=np.int8)
    for k, (_, va) in enumerate(split):
        folds[va] = k
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, folds)
    return folds


def save_preds(exp_id: str, oof: np.ndarray, test: np.ndarray) -> None:
    d = C.ART_DIR / "preds"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{exp_id}_oof.npy", oof)
    np.save(d / f"{exp_id}_test.npy", test)


def load_preds(exp_id: str) -> tuple[np.ndarray, np.ndarray]:
    d = C.ART_DIR / "preds"
    return np.load(d / f"{exp_id}_oof.npy"), np.load(d / f"{exp_id}_test.npy")


def log_experiment(row: dict) -> None:
    path = C.ART_DIR / "experiments.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def read_experiments() -> pd.DataFrame:
    path = C.ART_DIR / "experiments.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def run_cv(model_name: str, X: pd.DataFrame, y, X_test: pd.DataFrame, params: dict | None = None,
           feature_set: str = "base", notes: str = "", groups=None, tag: str | None = None):
    """K-fold training. Saves OOF + averaged test predictions and logs the run. Returns (exp_id, cv)."""
    y = np.asarray(y)
    folds = fold_ids(X, y, groups)
    n_cls = int(y.max()) + 1 if C.TASK == "multiclass" else None
    oof = np.zeros((len(X), n_cls) if n_cls else len(X))
    test = np.zeros((len(X_test), n_cls) if n_cls else len(X_test))
    scores, iters, imps = [], [], []
    t0 = time.time()
    for k in range(C.N_FOLDS):
        tr, va = folds != k, folds == k
        m = Model(model_name, params=params).fit(X[tr], y[tr], X[va], y[va])
        oof[va] = m.predict(X[va])
        test += m.predict(X_test) / C.N_FOLDS
        scores.append(score(y[va], oof[va]))
        iters.append(m.best_iteration)
        if (imp := m.importance()) is not None:
            imps.append(imp)
        print(f"  fold {k}: {scores[-1]:.5f}  best_iter={iters[-1]}", flush=True)
    cv = score(y, oof)
    exp_id = f"{datetime.now():%d-%H%M%S}_{tag or model_name}_{feature_set}"
    save_preds(exp_id, oof, test)
    if imps:
        d = C.ART_DIR / "importance"
        d.mkdir(parents=True, exist_ok=True)
        pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False).to_csv(d / f"{exp_id}.csv", header=["gain"])
    valid_iters = [i for i in iters if i]
    log_experiment(dict(
        exp_id=exp_id, time=f"{datetime.now():%a %H:%M}", model=model_name, features=feature_set,
        n_rows=len(X), n_feats=X.shape[1], metric=C.METRIC, cv=round(cv, 6),
        cv_std=round(float(np.std(scores)), 6), best_iter=int(np.mean(valid_iters)) if valid_iters else None,
        seconds=int(time.time() - t0), params=json.dumps(params or {}), notes=notes))
    print(f"==> {exp_id}  CV {C.METRIC} = {cv:.5f} ± {np.std(scores):.5f}  ({time.time() - t0:.0f}s)")
    return exp_id, cv
