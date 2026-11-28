"""Feature engineering.

Rules (they keep the pipeline leak-free and the inference path trivial):
  * every function in FEATURE_SETS is row-wise and stateless: ``fn(df) -> df``;
  * anything that learns from data (target / frequency encoding, scalers...) must
    be fitted inside the CV folds, never here;
  * add a new named set instead of editing an existing one, so experiments stay comparable.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


from .data import is_cat_like as _is_cat


def fe_missing_count(df: pd.DataFrame) -> pd.DataFrame:
    """Number of missing answers per row — often predictive in survey data."""
    df["n_missing"] = df.isna().sum(axis=1).astype("int16")
    return df


# --- Families B (nrc_*) and H (ctx_*): NRC VAD lexicon scores ----------------

def _bh_filler_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Columns holding a filler (0.5 or 0) because the words they need are absent."""
    n_hits = np.expm1(df["nrc_hit_count_log"]).round()
    scores = [c for c in df.columns if c.startswith(("nrc_", "ctx_"))
              and c not in ("nrc_hit_count_log", "nrc_word_coverage")]
    masks = {c: n_hits == 0 for c in scores}
    for c in ("ctx_valence_abs_adjacent_change", "ctx_arousal_abs_adjacent_change",
              "ctx_mixed_valence_local_fraction"):
        masks[c] = n_hits < 2
    masks["ctx_arousal_mean_negative"] = df["nrc_V_fraction_below_040"] == 0
    masks["ctx_arousal_mean_positive"] = df["nrc_V_fraction_above_060"] == 0
    masks["ctx_valence_std_high_arousal"] = df["ctx_high_arousal_fraction"] == 0
    for c in ("ctx_negation_scope_valence_mean", "ctx_negation_scope_arousal_mean"):
        masks[c] = df["ctx_negation_scope_hit_fraction"] == 0
    masks["ctx_intensifier_scope_magnitude_mean"] = df["ctx_intensifier_scope_hit_fraction"] == 0
    for c in ("ctx_before_exclamation_arousal_mean", "ctx_after_question_valence_mean"):
        masks[c] = df[c] == 0.5   # no count of "!" / "?" available: exact 0.5 as proxy
    return masks


def fe_bh_fillers_nan(df: pd.DataFrame) -> pd.DataFrame:
    """B/H fillers -> NaN, so trees learn a separate branch for 'absent' instead of 'neutral'."""
    for col, mask in _bh_filler_masks(df).items():
        df.loc[mask, col] = np.nan
    return df


def fe_bh_combos(df: pd.DataFrame) -> pd.DataFrame:
    """Combinations of B/H columns that trees cannot build with single-column splits."""
    n_hits = np.expm1(df["nrc_hit_count_log"]).round()
    for d in "VAD":   # mean over few words is noisy: shrink towards neutral 0.5
        df[f"nrc_{d}_shrunk"] = (n_hits * df[f"nrc_{d}_mean"] + 3 * 0.5) / (n_hits + 3)
    for d in "VA":    # net polarity
        df[f"nrc_{d}_balance"] = df[f"nrc_{d}_fraction_above_060"] - df[f"nrc_{d}_fraction_below_040"]
    # words after a negation have their valence flipped (v -> 1 - v)
    share = df["ctx_negation_scope_hit_fraction"]
    v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5)
    df["nrc_V_mean_negadj"] = df["nrc_V_mean"] + share * (1 - 2 * v_neg)
    return df


FEATURE_SETS: dict[str, list] = {
    "base": [],
    "missing": [fe_missing_count],
    "bh_nan": [fe_bh_fillers_nan],
    "bh_combos": [fe_bh_combos],
    "bh_combos_nan": [fe_bh_combos, fe_bh_fillers_nan],   # combos first: computed on raw values
}


def clean_names(df: pd.DataFrame) -> pd.DataFrame:
    """LightGBM rejects some characters in column names."""
    df.columns = [re.sub(r"[\[\]{}\":,<>]", "_", str(c)) for c in df.columns]
    return df


def build(df: pd.DataFrame, name: str = "base") -> pd.DataFrame:
    df = clean_names(df.copy())
    for fn in FEATURE_SETS[name]:
        df = fn(df)
    return df


def align_categories(train: pd.DataFrame, test: pd.DataFrame):
    """Give train and test identical categorical dtypes. Returns (train, test, dtypes)."""
    train, test = train.copy(), test.copy()
    dtypes = {}
    for col in train.columns:
        if _is_cat(train[col]) or (col in test and _is_cat(test[col])):
            vals = pd.concat([train[col], test[col]]).astype("object")
            dtypes[col] = pd.CategoricalDtype(pd.Index(vals.dropna().unique()))
    return apply_dtypes(train, dtypes), apply_dtypes(test, dtypes), dtypes


def apply_dtypes(df: pd.DataFrame, dtypes: dict) -> pd.DataFrame:
    """Cast columns to stored categorical dtypes (unknown categories become NaN)."""
    for col, dt in dtypes.items():
        if col in df:
            df[col] = df[col].astype("object").astype(dt)
    return df
