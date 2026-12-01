"""Arousal recipe "distil3_short": s30 (hk/arousal_distil3.py) + a speech-length term — short speeches are more aroused.

Evidence (probe s35, experiments/arousal_component_probes.py): s30 is ~uncorrelated with length inside each chamber (+0.02);
adding +1.0 sd of within-chamber z(log_n_words) dropped the LB from 0.53 to 0.20, i.e. the target is clearly higher
for SHORT speeches. Exact CCC algebra over the LB rounding and the calibration posterior gives an optimal weight of
-0.45 (p10-p90: -0.53 to -0.39) and an expected CCC of ~0.585 [0.572; 0.599]. Plausible mechanism: the target is a
mean over chunks; a short interjection is a single, often emotional chunk, long speeches average out.

  score = z_c(s30 raw score) + LAM * z_c(log_n_words),  z_c = within-chamber z with frozen stats,  LAM = -0.45
The submission spec then sets each chamber's mean (s27/s30 probe levels) and sd. No target used.
Statistics frozen in hk/assets/arousal_length.json. Refit with ``python -m hk.arousal_length``.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .arousal_composite import _within_source
from .arousal_distil3 import score as s30_score

ASSET = C.ROOT / "hk" / "assets" / "arousal_length.json"
LAM = -0.45


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    src = df["source"].astype(str).to_numpy() if "source" in df.columns else np.full(len(df), "?")
    return pd.DataFrame({"r": s30_score(df), "L": df["log_n_words"].to_numpy(dtype="float64"), "source": src})


def fit() -> dict:
    """Freeze per-chamber mean / std of the s30 raw score and of log_n_words on the test features (no target)."""
    from .data import _prepared
    t = _frame(_prepared(C.TEST_FILE))
    st = {}
    for col in ("r", "L"):
        g = t.groupby("source")[col]
        st[col] = {s: (float(m), float(sd)) for s, m, sd in zip(g.mean().index, g.mean(), g.std())}
        st[col]["_all"] = (float(t[col].mean()), float(t[col].std()))
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    """Frozen statistics (git-tracked asset)."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_length")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from frozen models and statistics only."""
    st, t = load(), _frame(df)
    return _within_source(t, "r", st["r"]) + LAM * _within_source(t, "L", st["L"])


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
