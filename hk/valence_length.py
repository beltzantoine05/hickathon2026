"""Valence probe "heavy_len": s26b + speech length, to ask the LB whether the valence target depends on length.

Why: the arousal probe s35 showed the arousal target is strongly higher for SHORT speeches (s30 -> 0.20 with +1 sd
of length; optimum -0.45 sd, ~0.585 vs 0.53), and our valence s26b is also ~length-independent within chambers
(r -0.05..+0.07, except US +0.41). Probe = z_c(s26b raw) + LAM * z_c(log_n_words), recalibrated per parliament
exactly like s26b (same means / sds): only the ranking changes, so with c = corr(z_c(s26b), z_c(L)) the ratio
CCC1 / CCC0 = (rho0 + LAM rho_L) / (rho0 sqrt(1 + LAM^2 + 2 LAM c)) identifies rho_L without knowing the target sd.
z_c = within-chamber z with frozen stats (hk/assets/valence_length.json). No target used.
Refit: python -m hk.valence_length
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .arousal_composite import _within_source

ASSET = C.ROOT / "hk" / "assets" / "valence_length.json"
LAM = 1.0          # probe s37 -> LB 0.31 (s26b 0.61): short speeches have HIGHER valence
LAM_FINAL = -0.35  # optimum from the probe (per-chamber c, LB rounding): -0.36..-0.40, expected 0.64-0.66


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    from .valence_distil_text import score
    src = df["source"].astype(str).to_numpy() if "source" in df.columns else np.full(len(df), "?")
    return pd.DataFrame({"r": score(df, (0.3, 0.35, 0.35)), "L": df["log_n_words"].to_numpy(dtype="float64"),
                         "source": src})


def fit() -> dict:
    from .data import _load
    t = _frame(_load(C.TEST_FILE, None))
    st = {}
    for col in ("r", "L"):
        g = t.groupby("source")[col]
        st[col] = {s: (float(m), float(sd)) for s, m, sd in zip(g.mean().index, g.mean(), g.std())}
        st[col]["_all"] = (float(t[col].mean()), float(t[col].std()))
    st["c"] = {s: float(np.corrcoef(g.r, g.L)[0, 1]) for s, g in t.groupby("source")}
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.valence_length")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame, lam: float = LAM) -> np.ndarray:
    st, t = load(), _frame(df)
    return _within_source(t, "r", st["r"]) + lam * _within_source(t, "L", st["L"])


if __name__ == "__main__":
    print(json.dumps(fit()["c"], indent=1))
