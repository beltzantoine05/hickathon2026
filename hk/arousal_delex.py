"""Arousal recipe "composite_delex": the composite with its lexicon part partly removed.

Evidence (implied correlations, eda/arousal_implied_corr.py, ml-strategist): at a known scale, the 5 arousal
uploads imply corr(target) ~0.20 for raw lexicon arousal (s01), ~0.25 for the shrunk lexicon (s03, = the `lex`
component of composite) against ~0.60 for `composite` (s05). Removing the lexicon direction shared with the
composite is predicted at CCC ~0.436 vs 0.40 (gain > 0 in 99% of simulations at +-0.02 LB error).
Two fixed weights, no GloVe weight: few LB-tuned parameters (the displayed LB is an interim subset).

  score = z(composite) - 0.25 * z(nrc_A_mean) - 0.25 * z(eb_A)      eb_A = (n*nrc_A_mean + 20*mu) / (n + 20)

z-scores use means / stds frozen in hk/assets/arousal_delex.json (test features, no target).
Refit with ``python -m hk.arousal_delex`` (after ``python -m hk.arousal_composite``).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .arousal_composite import score as composite_score

ASSET = C.ROOT / "hk" / "assets" / "arousal_delex.json"
K = 20.0
MU_A = 0.4605          # lexicon arousal mean over train + test (hk.unsup.NRC_MEAN, eb_mom prior)
WEIGHTS = {"composite": 1.0, "nrc": -0.25, "eb": -0.25}


def _parts(df: pd.DataFrame) -> dict[str, np.ndarray]:
    m = df["nrc_A_mean"].to_numpy(dtype="float64")
    n = np.expm1(df["nrc_hit_count_log"].to_numpy(dtype="float64"))
    return {"composite": composite_score(df), "nrc": m, "eb": (n * m + K * MU_A) / (n + K)}


def _z(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    x = np.where(np.isfinite(x), x, mu)
    return (x - mu) / max(sd, 1e-12)


def fit() -> dict:
    """Freeze the mean / std of each part on the test features; the target is never used."""
    from .data import _prepared
    p = _parts(_prepared(C.TEST_FILE))
    st = {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in p.items()}
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    """Frozen statistics (git-tracked asset)."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_delex")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from frozen statistics only."""
    st, p = load(), _parts(df)
    return sum(w * _z(p[k], *st[k]) for k, w in WEIGHTS.items())


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
