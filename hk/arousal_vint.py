"""Arousal recipe "delex_vint": the arousal reference (composite_delex, LB 0.43) + valence intensity.

Hypothesis (data-scout round 5, eda/arousal_round5.py): an emotionally marked speech (very positive or very
negative) is more activated. The composite's intensity part uses the noisy lexicon valence; our best valence
(teammate's `negint_glove_fr2`, hk.valence_nrc.score2, LB 0.54) measures it much better. The deviation from the
chamber's mean valence is almost independent of lexicon arousal (Spearman 0.07), which the target does not
follow. One change vs composite_delex, same scale.

  vint  = |V - mean_chamber(V)|,  V = hk.valence_nrc.score2(df)
  score = composite_delex + 0.5 * z(within-chamber z(vint), capped +-4)

Needs the NRC VAD lexicons of hk/nrc.py in data/external (like the valence submissions); without them
hk.preprocess warns and V degrades. Statistics frozen in hk/assets/arousal_vint.json (test features, no target).
Refit with ``python -m hk.arousal_vint`` (after ``python -m hk.arousal_delex``).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .arousal_composite import _within_source, _z
from .arousal_delex import score as delex_score

ASSET = C.ROOT / "hk" / "assets" / "arousal_vint.json"
WEIGHT = 0.5


def _valence(df: pd.DataFrame) -> np.ndarray:
    from .valence_nrc import score2
    return np.asarray(score2(df), dtype="float64")


def _vint_raw(df: pd.DataFrame, st: dict) -> np.ndarray:
    v = _valence(df)
    src = df["source"].astype(str) if "source" in df.columns else pd.Series("?", index=df.index)
    center = src.map(st["v_center"]).fillna(st["v_center"]["_all"]).to_numpy(dtype="float64")
    tmp = pd.DataFrame({"vint": np.abs(v - center), "source": src.to_numpy()}, index=df.index)
    return np.clip(_within_source(tmp, "vint", st["src_stats"]), -4, 4)


def fit() -> dict:
    """Freeze chamber valence centres and the within-chamber stats of the deviation (test features, no target)."""
    from .data import _prepared
    df = _prepared(C.TEST_FILE)
    src = df["source"].astype(str)
    v = pd.Series(_valence(df), index=df.index)
    st: dict = {"v_center": {s: float(m) for s, m in v.groupby(src).mean().items()}}
    st["v_center"]["_all"] = float(v.mean())
    vint = (v - src.map(st["v_center"])).abs()
    g = vint.groupby(src)
    st["src_stats"] = {s: (float(m), float(sd)) for s, m, sd in zip(g.mean().index, g.mean(), g.std())}
    st["src_stats"]["_all"] = (float(vint.mean()), float(vint.std()))
    z = _vint_raw(df, st)
    st["z_vint"] = (float(np.nanmean(z)), float(np.nanstd(z)))
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    """Frozen statistics (git-tracked asset)."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_vint")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from frozen statistics only."""
    st = load()
    return delex_score(df) + WEIGHT * _z(_vint_raw(df, st), *st["z_vint"])


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
