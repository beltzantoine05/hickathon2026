"""Blending of saved OOF predictions: greedy hill climbing (any metric) or linear stacking."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from . import config as C
from .cv import fold_ids, load_preds, log_experiment, save_preds
from .metrics import greater_is_better, score


def hill_climb(exp_ids: list[str], y, max_iter: int = 100):
    """Caruana-style greedy selection with replacement. Returns (weights, oof, test, cv)."""
    y = np.asarray(y)
    preds = [load_preds(e) for e in exp_ids]
    gib = greater_is_better()
    better = (lambda a, b: a > b) if gib else (lambda a, b: a < b)
    singles = [score(y, o) for o, _ in preds]
    best = int(np.argmax(singles) if gib else np.argmin(singles))
    counts = np.zeros(len(preds))
    counts[best] = 1
    cur, cur_score = preds[best][0].copy(), singles[best]
    for _ in range(max_iter):
        n = counts.sum()
        cands = [(score(y, (cur * n + o) / (n + 1)), i) for i, (o, _) in enumerate(preds)]
        s, i = max(cands) if gib else min(cands)
        if not better(s, cur_score):
            break
        cur = (cur * n + preds[i][0]) / (n + 1)
        cur_score = s
        counts[i] += 1
    w = counts / counts.sum()
    test = sum(wi * t for wi, (_, t) in zip(w, preds))
    return w, cur, test, cur_score


def linear_stack(exp_ids: list[str], y):
    """Non-negative linear stacking (regression) / logistic stacking (binary), fitted out-of-fold."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    y = np.asarray(y)
    preds = [load_preds(e) for e in exp_ids]
    O = np.column_stack([o for o, _ in preds])
    T = np.column_stack([t for _, t in preds])
    if C.TASK == "binary":
        logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        O, T = logit(O), logit(T)
        make = lambda: LogisticRegression(C=1.0, max_iter=1000)
        pred = lambda m, Z: m.predict_proba(Z)[:, 1]
    elif C.TASK == "regression":
        make = lambda: LinearRegression(positive=True)
        pred = lambda m, Z: m.predict(Z)
    else:
        raise ValueError("linear stacking supports regression/binary; use hill climbing for multiclass")
    folds = fold_ids(O, y)
    oof = np.zeros(len(y))
    for k in range(C.N_FOLDS):
        tr, va = folds != k, folds == k
        oof[va] = pred(make().fit(O[tr], y[tr]), O[va])
    final = make().fit(O, y)
    w = final.coef_.ravel()
    return w, oof, pred(final, T), score(y, oof)


def blend(exp_ids: list[str], y, method: str = "hill"):
    w, oof, test, cv = (hill_climb if method == "hill" else linear_stack)(exp_ids, y)
    exp_id = f"{datetime.now():%d-%H%M%S}_blend-{method}"
    save_preds(exp_id, oof, test)
    weights = {e: round(float(x), 4) for e, x in zip(exp_ids, w)}
    log_experiment(dict(exp_id=exp_id, time=f"{datetime.now():%a %H:%M}", model=f"blend-{method}",
                        features="-", n_rows=len(oof), n_feats=len(exp_ids), metric=C.METRIC,
                        cv=round(cv, 6), cv_std=None, best_iter=None, seconds=0,
                        params=json.dumps(weights), notes=""))
    print(f"==> {exp_id}  CV {C.METRIC} = {cv:.5f}")
    for e, x in weights.items():
        print(f"   {x:.3f}  {e}")
    return exp_id, cv
