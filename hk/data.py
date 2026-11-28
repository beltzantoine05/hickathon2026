"""Data loading with memory reduction and parquet caching."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def _read(name: str, nrows: int | None = None, usecols=None) -> pd.DataFrame:
    """Read a file given relative to data/, as an absolute path, or relative to the working directory."""
    path = C.DATA_DIR / name
    if not path.exists() and Path(name).exists():
        path = Path(name)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=usecols)
        return df.head(nrows) if nrows else df
    sep = "\t" if path.suffix == ".tsv" else ","
    return pd.read_csv(path, sep=sep, nrows=nrows, usecols=usecols, low_memory=False)


def is_cat_like(s: pd.Series) -> bool:
    """True for object / string / categorical columns (works with pandas 2 and 3)."""
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s))


def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numerics and turn low-cardinality strings into categories."""
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            df[col] = pd.to_numeric(s, downcast="float")
        elif pd.api.types.is_integer_dtype(s):
            df[col] = pd.to_numeric(s, downcast="integer")
        elif is_cat_like(s) and not isinstance(s.dtype, pd.CategoricalDtype) and s.nunique(dropna=True) < 0.5 * max(len(s), 1):
            df[col] = s.astype("category")
    return df


def _prepared(name: str, nrows: int | None = None) -> pd.DataFrame:
    """Raw file -> text re-attached (parquet layout) -> row-wise preprocessing (hk.preprocess)."""
    from .preprocess import attach_text, prepare_frame
    return reduce_memory(prepare_frame(attach_text(_read(name, nrows), name)))


def _load(name: str, nrows: int | None) -> pd.DataFrame:
    """Full loads are cached as parquet (10-50x faster on reload)."""
    from .preprocess import STATS_VERSION
    if nrows:
        return _prepared(name, nrows)
    cache = C.ART_DIR / "cache" / f"{Path(name).stem}_prep{STATS_VERSION}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = _prepared(name)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def attach_images(df: pd.DataFrame, split: str, live: bool = False) -> pd.DataFrame:
    """Merge image embeddings listed in config.IMAGE_FEATURES (precomputed, or recomputed if live)."""
    for name in C.IMAGE_FEATURES:
        if live:
            from .images import live_features
            emb = live_features(df, name)
        else:
            emb = pd.read_parquet(C.ART_DIR / "features" / f"{name}_{split}.parquet")
        if C.ID_COL:
            emb = emb.set_index("_key").reindex(df[C.ID_COL].to_numpy())
        else:
            emb = emb.drop(columns="_key").iloc[: len(df)]
        emb = emb.drop(columns="_key", errors="ignore").reset_index(drop=True)
        emb.columns = [f"{name}__{c}" for c in emb.columns]
        df = pd.concat([df.reset_index(drop=True), emb], axis=1)
    return df


def load_train(nrows: int | None = None) -> pd.DataFrame:
    """Train features with the target column attached."""
    df = _load(C.TRAIN_FILE, nrows)
    if C.TARGET_FILE:
        y = _read(C.TARGET_FILE, nrows)
        if C.ID_COL and C.ID_COL in y.columns and C.ID_COL in df.columns:
            df[C.TARGET] = df[C.ID_COL].map(y.set_index(C.ID_COL)[C.TARGET])
        else:
            col = C.TARGET if C.TARGET in y.columns else y.columns[-1]
            df[C.TARGET] = y[col].to_numpy()[: len(df)]
    return attach_images(df, "train")


def load_raw_train(nrows: int | None = None) -> pd.DataFrame:
    """Train table without image embeddings (used to compute them); preprocessed like every load."""
    return _load(C.TRAIN_FILE, nrows)


def load_test(nrows: int | None = None, live_images: bool = False) -> pd.DataFrame:
    return attach_images(_load(C.TEST_FILE, nrows), "test", live=live_images)


def test_ids(df_test: pd.DataFrame) -> np.ndarray:
    return df_test[C.ID_COL].to_numpy() if C.ID_COL else np.arange(len(df_test))


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target, removing ids and configured drop columns."""
    y = df[C.TARGET]
    drop = [C.TARGET, *C.DROP_COLS] + ([C.ID_COL] if C.ID_COL else [])
    return df.drop(columns=drop, errors="ignore"), y


def features_only(df: pd.DataFrame) -> pd.DataFrame:
    drop = [*C.DROP_COLS] + ([C.ID_COL] if C.ID_COL else []) + [C.TARGET]
    return df.drop(columns=drop, errors="ignore")
