"""Valence base score: lexicons and rules only, no learning (leaderboard CCC 0.56 on its own, submission s13).

Steps (each one validated on the leaderboard):
  1. Organisers' NRC VAD mean, negation-corrected: words in a negation scope have their valence flipped (v -> 1 - v).
  2. French speeches: pooled (word-count weighted) with our own NRC measure on the ORIGINAL French text, words
     matched by Snowball stem (hk/nrc.py, column own_V_s). Two measures with independent noise -> less noise.
  3. English speeches: replaced by our own NRC measure with courtesy / procedure words filtered out ("hon. Friend",
     "amendment": positive in the lexicon, neutral in meaning) (column own_V_f).
  4. Empirical-Bayes shrinkage towards the mean: s = (n * m + k * mu) / (n + k), k = 5, n = recognised words.
  5. Intensifiers ("very", "deeply") push the speech further from neutral: s += 0.5 * intensifier_share * (s - mu).
  6. English speeches: VADER (NLTK, rule-based) added as a second instrument with weight 1.0, keeping the English
     block's mean and standard deviation.
  score = z(s), with statistics frozen on the test features (no target) in hk/assets/valence_nrc6.json.

Requires the NRC lexicon (python -m hk.nrc download) and the VADER lexicon (nltk.download("vader_lexicon")).
Refit the frozen statistics with: python -m hk.valence_nrc
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

ASSET6 = C.ROOT / "hk" / "assets" / "valence_nrc6.json"
K6, VADER6 = 5, 1.0
FRENCH = ("assemblee", "senat")


def _f(df: pd.DataFrame, c: str) -> np.ndarray:
    return df[c].to_numpy(dtype="float64")


def _negation_corrected(df: pd.DataFrame) -> np.ndarray:
    share = _f(df, "ctx_negation_scope_hit_fraction")
    v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(dtype="float64")
    return _f(df, "nrc_V_mean") - 2 * share * (v_neg - 0.5)


def _raw6(df: pd.DataFrame, mu: float, k: float = K6) -> np.ndarray:
    """Steps 1 to 5."""
    m = _negation_corrected(df)
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    fr = df["source"].astype(str).isin(FRENCH).to_numpy()
    vs, ns = _f(df, "own_V_s"), _f(df, "own_n_s")
    ok = fr & np.isfinite(vs) & (ns > 0)
    m[ok] = (n[ok] * m[ok] + ns[ok] * vs[ok]) / (n[ok] + ns[ok])
    n[ok] = n[ok] + ns[ok]
    vf, nf = _f(df, "own_V_f"), _f(df, "own_n_f")
    ok = ~fr & np.isfinite(vf) & (nf > 0)
    m[ok], n[ok] = vf[ok], nf[ok]
    s = (n * m + k * mu) / (n + k)
    inten = np.nan_to_num(_f(df, "ctx_intensifier_scope_hit_fraction"))
    return s + 0.5 * inten * (s - mu)


def _blend6(s: np.ndarray, df: pd.DataFrame, st: dict) -> np.ndarray:
    """Step 6: English rows get VADER as a second instrument, keeping the English block's frozen mean / std."""
    s = s.copy()
    v = _f(df, "vader_f")
    en = ~df["source"].astype(str).isin(FRENCH).to_numpy() & np.isfinite(v)
    new = (s[en] - st["en"][0]) / st["en"][1] + VADER6 * (v[en] - st["vader"][0]) / st["vader"][1]
    s[en] = (new - st["new"][0]) / st["new"][1] * st["en"][1] + st["en"][0]
    return s


def fit6() -> dict:
    """Freeze the statistics of steps 4 and 6 on the test features (no target)."""
    from .data import _load
    df = _load(C.TEST_FILE, None)
    mu = float(np.nanmean(_negation_corrected(df)))
    s = _raw6(df, mu)
    v = _f(df, "vader_f")
    en = ~df["source"].astype(str).isin(FRENCH).to_numpy() & np.isfinite(v)
    st = {"mu": mu, "vader": (float(v[en].mean()), float(v[en].std())), "en": (float(s[en].mean()), float(s[en].std()))}
    new = (s[en] - st["en"][0]) / st["en"][1] + VADER6 * (v[en] - st["vader"][0]) / st["vader"][1]
    st["new"] = (float(new.mean()), float(new.std()))
    s = _blend6(s, df, st)
    st["s"] = (float(np.nanmean(s)), float(np.nanstd(s)))
    ASSET6.write_text(json.dumps(st, indent=1))
    return st


def _check_inputs(df: pd.DataFrame) -> None:
    """Fail loudly (instead of silently degrading) if the external lexicons were not installed on this machine."""
    fr = df["source"].astype(str).isin(FRENCH).to_numpy()
    if fr.any() and ("own_V_s" not in df or df.loc[fr, "own_V_s"].isna().all()):
        raise RuntimeError("NRC VAD lexicon missing: run `python -m hk.nrc download` before predicting.")
    if (~fr).any() and ("vader_f" not in df or df.loc[~fr, "vader_f"].isna().all()):
        raise RuntimeError("VADER lexicon missing: run `python -c \"import nltk; nltk.download('vader_lexicon')\"`.")


def score6(df: pd.DataFrame) -> np.ndarray:
    """Standardized base valence score (steps 1 to 6)."""
    _check_inputs(df)
    st = json.loads(ASSET6.read_text())
    s = _blend6(_raw6(df, st["mu"]), df, st)
    s = np.where(np.isfinite(s), s, st["s"][0])
    return (s - st["s"][0]) / st["s"][1]


if __name__ == "__main__":
    fit6()
    print(f"==> {ASSET6}")
