"""Submission files + a local log of the (limited) leaderboard budget."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from .cv import load_preds, read_experiments
from .data import _read

SUB_LOG = C.ART_DIR / "submissions.csv"


def classes() -> list | None:
    p = C.ART_DIR / "classes.json"
    return json.loads(p.read_text()) if p.exists() else None


def decode(pred: np.ndarray):
    """Turn model output into what the leaderboard expects (see config.SUB_FORMAT)."""
    if C.TASK == "regression" or C.SUB_FORMAT == "value":
        return pred
    cls = classes() or list(range(pred.shape[1] if pred.ndim == 2 else 2))
    if C.SUB_FORMAT == "proba":
        return pred if pred.ndim == 1 else pd.DataFrame(pred, columns=[str(c) for c in cls])
    lab = (pred >= 0.5).astype(int) if pred.ndim == 1 else pred.argmax(1)
    return np.asarray(cls, dtype=object)[lab]


def build_frame(ids, pred) -> pd.DataFrame:
    id_name = C.ID_COL or "id"
    out = decode(pred)
    if isinstance(out, pd.DataFrame):
        out.insert(0, id_name, ids)
        return out
    return pd.DataFrame({id_name: ids, C.SUB_TARGET_NAME or C.TARGET: out})


def make(exp_id: str) -> str:
    _, test = load_preds(exp_id)
    ids = _read(C.TEST_FILE, usecols=[C.ID_COL])[C.ID_COL].to_numpy() if C.ID_COL else np.arange(len(test))
    sub = build_frame(ids, test)
    if C.SAMPLE_SUB_FILE:
        sample = _read(C.SAMPLE_SUB_FILE)
        assert len(sample) == len(sub), f"row count {len(sub)} != sample {len(sample)}"
        sub.columns = list(sample.columns)[: sub.shape[1]]
        sub = sample[[sample.columns[0]]].merge(sub, on=sample.columns[0], how="left")
    assert not sub.isna().any().any(), "NaN in submission"
    d = C.ART_DIR / "submissions"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"sub_{exp_id}.csv"
    sub.to_csv(path, index=False)
    exps = read_experiments()
    cv = exps.loc[exps.exp_id == exp_id, "cv"].iloc[0] if len(exps) and (exps.exp_id == exp_id).any() else None
    row = dict(file=path.name, exp_id=exp_id, cv=cv, created=f"{datetime.now():%a %H:%M}", uploaded=False, lb=None)
    pd.DataFrame([row]).to_csv(SUB_LOG, mode="a", header=not SUB_LOG.exists(), index=False)
    print(f"==> {path}  ({len(sub)} rows) — NOT uploaded yet. After uploading: "
          f"python -m hk.run record --exp {exp_id} --lb <score>")
    return str(path)


def record(exp_id: str, lb: float) -> None:
    log = pd.read_csv(SUB_LOG)
    log.loc[log.exp_id == exp_id, ["uploaded", "lb"]] = [True, lb]
    log.to_csv(SUB_LOG, index=False)
    used = int(log.uploaded.astype(str).eq("True").sum())
    print(f"==> recorded. Leaderboard budget: {used}/{C.MAX_SUBMISSIONS} used")
    print(log[log.uploaded.astype(str).eq("True")][["exp_id", "cv", "lb"]].to_string(index=False))
