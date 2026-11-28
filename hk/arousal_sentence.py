"""Arousal recipe "sentence model" (ml-strategist round 2, eda/recipes_round2.py).

Hypothesis: the target arousal comes from another evaluator that reacts to more than word-level lexicon
arousal (LB: lexicon-arousal recipes only correlate ~0.18 with it). Signal = shrunk lexicon arousal
+ dominance + emotional magnitude |valence - neutral| + sentence cues (exclamations, "we", questions).

  EB_x  = (n * nrc_x_mean + k_x * mu_source_x) / (n + k_x)        k_V 39, k_A 70, k_D 55 (target-free)
  heat  = z(EB_A) + 0.5 z(EB_D) + 0.5 z(|EB_V - mean_source(EB_V)|)
  score = z(heat) + 0.3 z(exclamation_density) + 0.2 z(en_pronoun_we_density) + 0.2 z(question_density)

Every mean / std is frozen in hk/assets/arousal_sentence.json (fitted on the test features, no target).
Refit with ``python -m hk.arousal_sentence``.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

ASSET = C.ROOT / "hk" / "assets" / "arousal_sentence.json"
K = {"V": 39.0, "A": 70.0, "D": 55.0}
CUES = {"exclamation_density": 0.3, "en_pronoun_we_density": 0.2, "question_density": 0.2}


def _f(df, c) -> np.ndarray:
    return df[c].to_numpy(dtype="float64")


def _parts(df: pd.DataFrame, st: dict) -> dict[str, np.ndarray]:
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    src = df["source"].astype(str)
    eb = {}
    for ax in "VAD":
        mu = src.map(st["src_mean"][ax]).fillna(st["glob_mean"][ax]).to_numpy(dtype="float64")
        eb[ax] = (n * _f(df, f"nrc_{ax}_mean") + K[ax] * mu) / (n + K[ax])
    eb_v_center = src.map(st["eb_v_src_mean"]).fillna(np.mean(list(st["eb_v_src_mean"].values()))).to_numpy(dtype="float64")
    out = {"eb_A": eb["A"], "eb_D": eb["D"], "abs_V": np.abs(eb["V"] - eb_v_center)}
    out.update({c: _f(df, c) for c in CUES})
    return out


def _z(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    x = np.where(np.isfinite(x), x, mu)
    return (x - mu) / max(sd, 1e-12)


def _heat(p: dict, st: dict) -> np.ndarray:
    zs = st["z"]
    return _z(p["eb_A"], *zs["eb_A"]) + 0.5 * _z(p["eb_D"], *zs["eb_D"]) + 0.5 * _z(p["abs_V"], *zs["abs_V"])


def fit() -> dict:
    """Freeze every statistic on the test features (no target involved)."""
    cols = ["source", "nrc_hit_count_log", "nrc_V_mean", "nrc_A_mean", "nrc_D_mean", *CUES]
    df = pd.read_parquet(C.DATA_DIR / "parquet" / "x_test_final.parquet", columns=cols)
    src = df["source"].astype(str)
    st: dict = {"src_mean": {ax: df.groupby(src)[f"nrc_{ax}_mean"].mean().to_dict() for ax in "VAD"},
                "glob_mean": {ax: float(df[f"nrc_{ax}_mean"].mean()) for ax in "VAD"}}
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    eb_v = (n * _f(df, "nrc_V_mean") + K["V"] * src.map(st["src_mean"]["V"]).to_numpy()) / (n + K["V"])
    st["eb_v_src_mean"] = pd.Series(eb_v).groupby(src.to_numpy()).mean().to_dict()
    p = _parts(df, st)
    st["z"] = {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in p.items()}
    h = _heat(p, st)
    st["z"]["heat"] = (float(np.mean(h)), float(np.std(h)))
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_sentence")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from frozen statistics only."""
    st = load()
    p = _parts(df, st)
    s = _z(_heat(p, st), *st["z"]["heat"])
    for c, w in CUES.items():
        s = s + w * _z(p[c], *st["z"][c])
    return s


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
