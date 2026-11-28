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


# ---------------------------------------------------------------- family A (style / length / punctuation)
A_REDUNDANT = ["log_n_tokens", "hapax_type_fraction", "question_present", "exclamation_present"]  # |rho| > 0.96


def fe_A(df: pd.DataFrame) -> pd.DataFrame:
    """Length regimes, length-corrected richness, absolute punctuation counts, within-chamber z-scores.

    Uses only row values plus the frozen target-free per-source means (hk.preprocess).
    """
    from .preprocess import A_SOURCE_Z, load_stats
    n_words = np.expm1(df["log_n_words"])
    n_tokens = np.expm1(df["log_n_tokens"])
    df["n_words"] = n_words.astype("float32")
    df["is_short"] = (n_words < 10).astype("int8")
    df["is_empty"] = (n_words < 1).astype("int8")
    # type/token ratio mechanically falls with length; Guiraud's index = types / sqrt(words) does not.
    df["guiraud"] = (df["type_token_ratio"] * np.sqrt(n_words)).astype("float32")
    df["n_exclamations"] = (df["exclamation_density"] / 100 * n_tokens).round().astype("float32")
    df["n_questions"] = (df["question_density"] / 100 * n_tokens).round().astype("float32")
    df["emotive_punct_density"] = (df["exclamation_density"] + df["question_density"]
                                   + df["ellipsis_density"] + df["repeated_punctuation_density"]).astype("float32")
    # A "!" in the Assemblée is not the same signal as in the US Congress (almost none there).
    st = load_stats()
    src = df["source"].astype(str)
    for c in A_SOURCE_Z:
        df[f"{c}_src_z"] = ((df[c] - src.map(st["src_mean"][c])) / src.map(st["src_std"][c])).astype("float32")
    return df.drop(columns=[c for c in A_REDUNDANT if c in df.columns])


# ---------------------------------------------------------------- family D (GloVe 50D mean vectors)
def fe_D(df: pd.DataFrame) -> pd.DataFrame:
    """Raw GloVe kept; adds norm, lexicon axis, lexicon-vs-semantics gap, atypicality and cluster distances.

    The ridge, centroids and KMeans are frozen target-free statistics (hk.preprocess).
    """
    from .preprocess import GLOVE, _clean_directions, load_stats
    st = load_stats()
    g = df[GLOVE].to_numpy(dtype="float64", copy=True)
    ok = ~np.isnan(g).any(axis=1)
    df["glove_norm"] = np.linalg.norm(np.nan_to_num(g), axis=1).astype("float32")
    gc = np.full_like(g, np.nan)
    gc[ok] = _clean_directions(g[ok], st["glove_mu"], st["glove_top"])

    # Lexicon axis: what the global meaning of the speech predicts for the NRC word average.
    for t, short in (("nrc_V_mean", "V"), ("nrc_A_mean", "A")):
        proj = np.full(len(df), np.nan)
        proj[ok] = st["lexicon_ridge"][t].predict(g[ok])
        df[f"glove_proj_{short}"] = proj.astype("float32")
        if t in df.columns:  # gap = negation, irony, politeness formulas...
            df[f"lex_minus_sem_{short}"] = (df[t] - proj).astype("float32")

    def cos_to(centroids: np.ndarray) -> np.ndarray:
        return np.where(ok, np.einsum("ij,ij->i", np.nan_to_num(gc), centroids), np.nan).astype("float32")

    src = df["source"].astype(str).to_numpy()
    zero = np.zeros(len(GLOVE))
    df["cos_src_centroid"] = cos_to(np.stack([st["src_centroid"].get(s, zero) for s in src]))
    years = df["year"].fillna(-1).astype(int).to_numpy() if "year" in df else np.full(len(df), -1)
    df["cos_src_year_centroid"] = cos_to(np.stack([st["src_year_centroid"].get((s, y), st["src_centroid"].get(s, zero))
                                                   for s, y in zip(src, years)]))
    df["cos_procedural"] = cos_to(np.tile(st["procedural_centroid"], (len(df), 1)))

    dist = np.full((len(df), st["kmeans"].n_clusters), np.nan, dtype="float32")
    dist[ok] = st["kmeans"].transform(gc[ok])
    df = pd.concat([df, pd.DataFrame(dist, index=df.index, columns=[f"glove_km_dist_{k:02d}" for k in range(dist.shape[1])])], axis=1)
    return df


FEATURE_SETS: dict[str, list] = {
    "base": [],
    "missing": [fe_missing_count],
    "A": [fe_A],
    "D": [fe_D],
    "AD": [fe_A, fe_D],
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
