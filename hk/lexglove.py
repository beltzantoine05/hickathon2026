"""Recipes V2 / A2 "lexicon consensus shrunk towards a GloVe prior" (used by the arousal composite).

For each speech and each axis (V = valence, A = arousal):
  1. g      = LightGBM(GloVe 50D) -> predicted lexicon mean nrc_{axis}_mean  ("what the overall meaning suggests")
  2. v_j    = 5 lexicon measures of the speech (mean, median, quantiles, shares...)
  3. prior_j = a_j + b_j * g        (g mapped to the unit of measure j; line fitted on speeches with n >= 5)
  4. s_j    = (n * v_j + K * prior_j) / (n + K)      n = lexicon words matched, K = 30
  5. z_j    = (s_j - mean_j) / std_j
  6. score  = mean_j z_j            (then rescaled to the target scale by hk.unsup)

Every fitted quantity (2 LightGBM models, a_j, b_j, mean_j, std_j) is frozen in hk/assets/lex_glove.joblib:
the target is never used. Refit with ``python -m hk.lexglove`` (needs data/parquet).
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .preprocess import GLOVE

ASSET = C.ROOT / "hk" / "assets" / "lex_glove.joblib"
K = 30
MIN_HITS_FIT = 5


def _f(df, c) -> np.ndarray:
    return df[c].to_numpy(dtype="float64")


def measures(df: pd.DataFrame, axis: str) -> dict[str, np.ndarray]:
    """The 5 lexicon 'judges' of one speech, per axis."""
    if axis == "A":
        return {
            "mean": _f(df, "nrc_A_mean"),
            "median": _f(df, "nrc_A_median"),
            "q90": _f(df, "nrc_A_q90"),
            "net_share": _f(df, "nrc_A_fraction_above_060") - _f(df, "nrc_A_fraction_below_040"),
            "high_share": _f(df, "ctx_high_arousal_fraction"),
        }
    neg_v = _f(df, "ctx_negation_scope_valence_mean")
    return {
        # words in a negation scope are flipped around 0.5 ("not good" is not positive)
        "negcorr": _f(df, "nrc_V_mean") - 2 * _f(df, "ctx_negation_scope_hit_fraction") * (neg_v - 0.5),
        "median": _f(df, "nrc_V_median"),
        "qmid": (_f(df, "nrc_V_q10") + _f(df, "nrc_V_q90")) / 2,
        "net_share": _f(df, "nrc_V_fraction_above_060") - _f(df, "nrc_V_fraction_below_040"),
        "extreme": _f(df, "ctx_extreme_positive_fraction") - _f(df, "ctx_extreme_negative_fraction"),
    }


def n_hits(df: pd.DataFrame) -> np.ndarray:
    return np.expm1(_f(df, "nrc_hit_count_log"))


def fit() -> dict:
    """Fit and freeze every parameter (target-free): GloVe proxies on train, lines and z-stats on test."""
    import lightgbm as lgb
    d = C.DATA_DIR / "parquet"
    need = list(dict.fromkeys(GLOVE + ["nrc_hit_count_log", "nrc_V_mean", "nrc_A_mean", "nrc_A_median", "nrc_A_q90",
                                       "nrc_A_fraction_above_060", "nrc_A_fraction_below_040", "ctx_high_arousal_fraction",
                                       "ctx_negation_scope_valence_mean", "ctx_negation_scope_hit_fraction", "nrc_V_median",
                                       "nrc_V_q10", "nrc_V_q90", "nrc_V_fraction_above_060", "nrc_V_fraction_below_040",
                                       "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction"]))
    tr = pd.read_parquet(d / "x_train_final.parquet", columns=need)
    te = pd.read_parquet(d / "x_test_final.parquet", columns=need)
    tr = tr[n_hits(tr) >= MIN_HITS_FIT].sample(400_000, random_state=0)
    out: dict = {"K": K}
    n = n_hits(te)
    fit_mask = n >= MIN_HITS_FIT
    for axis in "AV":
        model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.08, num_leaves=63, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
        model.fit(tr[GLOVE], tr[f"nrc_{axis}_mean"])
        g = model.predict(te[GLOVE])
        lines, zstats, zs = {}, {}, []
        for name, v in measures(te, axis).items():
            m = fit_mask & np.isfinite(v)
            b, a = np.polyfit(g[m], v[m], 1)
            s = (n * v + K * (a + b * g)) / (n + K)
            lines[name] = (float(a), float(b))
            zstats[name] = (float(np.nanmean(s)), float(np.nanstd(s)))
            zs.append((s - zstats[name][0]) / zstats[name][1])
        out[axis] = {"model": model, "lines": lines, "zstats": zstats}
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, ASSET, compress=3)
    load.cache_clear()
    return out


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.lexglove")
    return joblib.load(ASSET)


def score(df: pd.DataFrame, axis: str) -> np.ndarray:
    """Row-wise recipe score (unitless, ~ z-scale). Uses only frozen parameters."""
    p = load()[axis]
    g = p["model"].predict(df[GLOVE])
    n = n_hits(df)
    zs = []
    for name, v in measures(df, axis).items():
        a, b = p["lines"][name]
        s = (n * v + load()["K"] * (a + b * g)) / (n + load()["K"])
        mu, sd = p["zstats"][name]
        zs.append((s - mu) / sd)
    return np.nanmean(np.stack(zs), axis=0)


if __name__ == "__main__":
    o = fit()
    print(f"==> {ASSET} ({ASSET.stat().st_size / 1e6:.1f} MB)")
