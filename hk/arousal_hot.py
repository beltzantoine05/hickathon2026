"""Arousal recipe "delex_hot": the best arousal recipe (composite_delex, LB 0.43) + hot emotions.

Hypothesis (data-scout prototype, eda/arousal_hot_emotions.py): anger / fear / surprise are high-activation
emotions, information different from the VAD arousal axis that the target does not follow (implied rho ~0.2).
hot_share (hk/hot_emotions.py, NRC EmoLex) covers French and English; French levels are ~2x English ones,
so it is z-scored within chamber. One change vs composite_delex, same scale; weight 0.3 = one composite component (unit weights).

  score = composite_delex + 0.3 * z(within-chamber z(hot_share), capped +-4)

If the lexicon is unavailable, hot_share is NaN -> z = 0 -> the score equals composite_delex (no crash).
Statistics frozen in hk/assets/arousal_hot.json (test features, no target).
Refit with ``python -m hk.arousal_hot`` (after ``python -m hk.arousal_delex``).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .arousal_composite import _within_source, _z
from .arousal_delex import score as delex_score

ASSET = C.ROOT / "hk" / "assets" / "arousal_hot.json"
COL = "hot_share"
WEIGHT = 0.3   # = weight of one composite component as a 6th signal: (1/6) / sd(composite) ~ 0.30


def _hot_raw(df: pd.DataFrame, st: dict) -> np.ndarray:
    if COL not in df.columns:
        return np.full(len(df), st["z_hot"][0])
    return np.clip(_within_source(df, COL, st["src_stats"]), -4, 4)


def fit() -> dict:
    """Freeze within-chamber and global statistics of hot_share on the test features (no target)."""
    from .data import _prepared
    df = _prepared(C.TEST_FILE)
    assert df[COL].notna().any(), "hot_share is all NaN: NRC EmoLex unavailable (data/external)"
    g = df.groupby(df["source"].astype(str))[COL]
    st: dict = {"src_stats": {s: (float(m), float(sd)) for s, m, sd in zip(g.mean().index, g.mean(), g.std())}}
    st["src_stats"]["_all"] = (float(df[COL].mean()), float(df[COL].std()))
    h = _hot_raw(df, st)
    st["z_hot"] = (float(np.nanmean(h)), float(np.nanstd(h)))
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    """Frozen statistics (git-tracked asset; contains no lexicon content)."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_hot")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from frozen statistics only."""
    st = load()
    return delex_score(df) + WEIGHT * _z(_hot_raw(df, st), *st["z_hot"])


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
