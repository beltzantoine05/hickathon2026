"""Arousal recipe "composite": five distinct, label-free arousal signals averaged with unit weights.

Why: the 3 leaderboard scores imply that lexicon-arousal recipes correlate only ~0.2 with the target
(another evaluator, STATE 28/11 18h). The signals below cover different mechanisms and are weakly
correlated with each other (|r| <= 0.3 except lexicon/semantics 0.55), so their average is more robust
than any single one. Unit weights on z-scores ("improper linear model", Dawes 1979): without labels,
any tuned weight would be arbitrary.

  lex       shrunk lexicon arousal (n*nrc_A_mean + 20*mu) / (n + 20)            word-level emotion, denoised
  semantic  GloVe -> lexicon arousal (LightGBM frozen in hk/assets/lex_glove.joblib)  overall meaning
  cues      z(exclamation_density) + z(question_density)                      rhetoric / theatricality
  heat      z(ctx_negative_high_arousal_fraction) + z(|shrunk valence - mean|)  emotional intensity
  calm      -is_procedural                                                    procedural formulas are calm

Every mean / std is frozen in hk/assets/arousal_composite.json (fitted on the test features, no target).
Refit with ``python -m hk.arousal_composite``.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .lexglove import load as load_lexglove
from .preprocess import GLOVE

ASSET = C.ROOT / "hk" / "assets" / "arousal_composite.json"
K = {"A": 20.0, "V": 11.0}               # noise-model shrinkage (same as the eb_mom recipe)
COMPONENTS = ["lex", "semantic", "cues", "heat", "calm"]


def _f(df, c) -> np.ndarray:
    return df[c].to_numpy(dtype="float64")


def _z(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    """Standardise with frozen stats; capped at +-4 so heavy tails (e.g. '!' density) cannot dominate."""
    x = np.where(np.isfinite(x), x, mu)
    return np.clip((x - mu) / max(sd, 1e-12), -4, 4)


def _raw_parts(df: pd.DataFrame, glob_mean: dict) -> dict[str, np.ndarray]:
    """Row-wise raw signals before standardisation."""
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    eb = {ax: (n * _f(df, f"nrc_{ax}_mean") + K[ax] * glob_mean[ax]) / (n + K[ax]) for ax in "AV"}
    return {
        "lex": eb["A"],
        "semantic": load_lexglove()["A"]["model"].predict(df[GLOVE]),
        "exclamation": _f(df, "exclamation_density"),
        "question": _f(df, "question_density"),
        "neg_hot": _f(df, "ctx_negative_high_arousal_fraction"),
        "abs_v": np.abs(eb["V"] - glob_mean["V_eb"]),
        "calm": -_f(df, "is_procedural"),
    }


def _components(p: dict, zs: dict) -> dict[str, np.ndarray]:
    z = {k: _z(v, *zs[k]) for k, v in p.items()}
    return {"lex": z["lex"], "semantic": z["semantic"], "cues": z["exclamation"] + z["question"],
            "heat": z["neg_hot"] + z["abs_v"], "calm": z["calm"]}


def fit() -> dict:
    """Freeze every statistic on the (preprocessed) test features; the target is never used."""
    from .data import _prepared
    df = _prepared(C.TEST_FILE)
    glob = {ax: float(df[f"nrc_{ax}_mean"].mean()) for ax in "AV"}
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    glob["V_eb"] = float(np.mean((n * _f(df, "nrc_V_mean") + K["V"] * glob["V"]) / (n + K["V"])))
    st: dict = {"glob_mean": glob}
    p = _raw_parts(df, glob)
    st["z"] = {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in p.items()}
    comp = _components(p, st["z"])
    st["zc"] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in comp.items()}
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_composite")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless): mean of the five standardised components, frozen statistics only."""
    st = load()
    comp = _components(_raw_parts(df, st["glob_mean"]), st["z"])
    return np.mean([_z(comp[k], *st["zc"][k]) for k in COMPONENTS], axis=0)


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
