"""Arousal recipe "hot_neg": delex_hot (s10 ranking) + signed negativity.

Hypothesis (ml-strategist round 8, eda/arousal_new_dirs.py): the target is a model's arousal scored per chunk;
such models tend to read threat / anger / conflict language as activation, i.e. negative speeches score higher.
Our best valence (teammate's `negint_glove_fr2`, hk.valence_nrc.score2, LB 0.54) is almost uncorrelated with
the delex_hot ranking (-0.07), so this is new information. Unlike delex_vint (|V - centre|, both directions),
only the negative side counts here. One change vs delex_hot, same scale; weight 0.3 = one composite component.

  neg   = -(within-chamber z(V)),  V = hk.valence_nrc.score2(df)
  score = delex_hot + 0.3 * z(neg, capped +-4)

Needs the NRC VAD lexicons of hk/nrc.py in data/external (like the valence submissions); without them
hk.preprocess warns and V degrades. Statistics frozen in hk/assets/arousal_neg.json (test features, no target).
Refit with ``python -m hk.arousal_neg`` (after ``python -m hk.arousal_hot``).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .arousal_composite import _within_source, _z
from .arousal_hot import score as hot_score

ASSET = C.ROOT / "hk" / "assets" / "arousal_neg.json"
WEIGHT = 0.3


def _valence(df: pd.DataFrame) -> np.ndarray:
    from .valence_nrc import score2
    return np.asarray(score2(df), dtype="float64")


def _neg_raw(df: pd.DataFrame, st: dict) -> np.ndarray:
    src = df["source"].astype(str) if "source" in df.columns else pd.Series("?", index=df.index)
    tmp = pd.DataFrame({"v": _valence(df), "source": src.to_numpy()}, index=df.index)
    return -np.clip(_within_source(tmp, "v", st["src_stats"]), -4, 4)


def fit() -> dict:
    """Freeze the within-chamber stats of the valence score (test features, no target)."""
    from .data import _prepared
    df = _prepared(C.TEST_FILE)
    src = df["source"].astype(str)
    g = pd.Series(_valence(df), index=df.index).groupby(src)
    st: dict = {"src_stats": {s: (float(m), float(sd)) for s, m, sd in zip(g.mean().index, g.mean(), g.std())}}
    v = _valence(df)
    st["src_stats"]["_all"] = (float(np.nanmean(v)), float(np.nanstd(v)))
    n = _neg_raw(df, st)
    st["z_neg"] = (float(np.nanmean(n)), float(np.nanstd(n)))
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    """Frozen statistics (git-tracked asset)."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_neg")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from frozen statistics only."""
    st = load()
    return hot_score(df) + WEIGHT * _z(_neg_raw(df, st), *st["z_neg"])


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
