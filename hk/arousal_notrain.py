"""Arousal recipe "delex_notrain": composite_delex (s13) without its only trained part, no model fitted at all.

Why: mentors said (STATE, dim. 29 nov.) that training any model — even label-free, from scratch — may be
forbidden; question re-asked on Sunday 10h. The composite's `semantic` component is a LightGBM (lex_glove), and
s16 adds a second one (distillation). This recipe keeps only formulas and frozen means / stds:

  composite4 = mean of the 4 label-free components lex, cues, heat, calm (hk/arousal_composite.py, same stats)
  score      = z(composite4) - 0.25 * z(nrc_A_mean) - 0.25 * z(eb_A)          (same delex weights as s13)

Statistics frozen in hk/assets/arousal_notrain.json (test features, no target); the component stats are the
ones already frozen in hk/assets/arousal_composite.json. Refit with ``python -m hk.arousal_notrain``.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .arousal_composite import K as K_EB, _f, _within_source, _z, load as load_composite
from .arousal_delex import K, MU_A, WEIGHTS, _z as _z_free

ASSET = C.ROOT / "hk" / "assets" / "arousal_notrain.json"
COMPONENTS = ["lex", "cues", "heat", "calm"]          # composite minus `semantic` (the LightGBM)


def _composite4(df: pd.DataFrame) -> np.ndarray:
    st = load_composite()
    g, ss = st["glob_mean"], st["src_stats"]
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    eb = {ax: (n * _f(df, f"nrc_{ax}_mean") + K_EB[ax] * g[ax]) / (n + K_EB[ax]) for ax in "AV"}
    raw = {
        "lex": eb["A"],
        "exclamation": _within_source(df, "exclamation_density", ss["exclamation_density"]),
        "question": _within_source(df, "question_density", ss["question_density"]),
        "neg_hot": _f(df, "ctx_negative_high_arousal_fraction"),
        "abs_v": np.abs(eb["V"] - g["V_eb"]),
        "calm": -_f(df, "is_procedural") if "is_procedural" in df.columns else np.zeros(len(df)),
    }
    z = {k: _z(v, *st["z"][k]) for k, v in raw.items()}
    comp = {"lex": z["lex"], "cues": z["exclamation"] + z["question"],
            "heat": z["neg_hot"] + z["abs_v"], "calm": z["calm"]}
    return np.mean([_z(comp[k], *st["zc"][k]) for k in COMPONENTS], axis=0)


def _parts(df: pd.DataFrame) -> dict[str, np.ndarray]:
    m = _f(df, "nrc_A_mean")
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    return {"composite": _composite4(df), "nrc": m, "eb": (n * m + K * MU_A) / (n + K)}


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
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_notrain")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from frozen statistics only."""
    st, p = load(), _parts(df)
    return sum(w * _z_free(p[k], *st[k]) for k, w in WEIGHTS.items())


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
