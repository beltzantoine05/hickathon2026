"""Feature engineering.

Rules (they keep the pipeline leak-free and the inference path trivial):
  * every function in FEATURE_SETS is row-wise and stateless: ``fn(df) -> df``;
  * anything that learns from data (target / frequency encoding, scalers...) must
    be fitted inside the CV folds, never here;
  * add a new named set instead of editing an existing one, so experiments stay comparable.
"""
from __future__ import annotations

import re

import pandas as pd


from .data import is_cat_like as _is_cat


def fe_missing_count(df: pd.DataFrame) -> pd.DataFrame:
    """Number of missing answers per row — often predictive in survey data."""
    df["n_missing"] = df.isna().sum(axis=1).astype("int16")
    return df


FEATURE_SETS: dict[str, list] = {
    "base": [],
    "missing": [fe_missing_count],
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
