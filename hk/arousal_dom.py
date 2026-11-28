"""Arousal recipe "composite_dom": the 5-signal composite + lexicon dominance as a 6th signal.

Hypothesis (ml-strategist round 3, validation-guardian): in VAD lexicons and in learned VAD models,
dominance and arousal move together; if the target comes from such a model, dominance carries arousal
signal that the composite lacks (Spearman 0.25 with composite, 0.35 with its lexicon part).
One change vs `composite`, same scale.

  dom   = (n * nrc_D_mean + 20 * mu_D) / (n + 20)     shrunk like the lexicon-arousal component (short texts are noisy)
  z6    = within-chamber z(dom), capped +-4, then standardised
          (a global z would encode the chamber: AN -0.25 sd, US +0.31 sd)
  score = (5 * composite + z6) / 6                    unit weights over 6 standardised components

Statistics frozen in hk/assets/arousal_dom.json (test features, no target).
Refit with ``python -m hk.arousal_dom`` (after ``python -m hk.arousal_composite``).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .arousal_composite import _z, score as composite_score

ASSET = C.ROOT / "hk" / "assets" / "arousal_dom.json"
K = 20.0


def _dom(df: pd.DataFrame, mu: float) -> np.ndarray:
    n = np.expm1(df["nrc_hit_count_log"].to_numpy(dtype="float64"))
    return (n * df["nrc_D_mean"].to_numpy(dtype="float64") + K * mu) / (n + K)


def _z6_raw(df: pd.DataFrame, st: dict) -> np.ndarray:
    d = _dom(df, st["mu_D"])
    src = df["source"].astype(str) if "source" in df.columns else pd.Series("?", index=df.index)
    stats = st["src_stats"]
    mu = src.map({s: v[0] for s, v in stats.items()}).fillna(stats["_all"][0]).to_numpy(dtype="float64")
    sd = src.map({s: v[1] for s, v in stats.items()}).fillna(stats["_all"][1]).to_numpy(dtype="float64")
    z = (d - mu) / np.maximum(sd, 1e-12)
    return np.clip(np.where(np.isfinite(z), z, 0.0), -4, 4)


def fit() -> dict:
    """Freeze the dominance prior, the within-chamber and the global statistics on the test features."""
    from .data import _prepared
    df = _prepared(C.TEST_FILE)
    st: dict = {"mu_D": float(df["nrc_D_mean"].mean())}
    d = pd.Series(_dom(df, st["mu_D"]), index=df.index)
    g = d.groupby(df["source"].astype(str))
    st["src_stats"] = {s: (float(m), float(sd)) for s, m, sd in zip(g.mean().index, g.mean(), g.std())}
    st["src_stats"]["_all"] = (float(d.mean()), float(d.std()))
    z6 = _z6_raw(df, st)
    st["z6"] = (float(z6.mean()), float(z6.std()))
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    """Frozen statistics (git-tracked asset)."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_dom")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from frozen statistics only."""
    st = load()
    return (5 * composite_score(df) + _z(_z6_raw(df, st), *st["z6"])) / 6


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
