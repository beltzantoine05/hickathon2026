"""Data loading: csv / parquet reading, memory reduction, preprocessing and a parquet cache for full loads."""
from __future__ import annotations

from pathlib import Path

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
    return df.copy()   # de-fragment after column-wise downcasting


def _prepared(name: str, nrows: int | None = None) -> pd.DataFrame:
    """Raw file -> text re-attached (parquet layout) -> row-wise preprocessing (hk.preprocess)."""
    from .preprocess import attach_text, prepare_frame
    return reduce_memory(prepare_frame(attach_text(_read(name, nrows), name)))


def _load(name: str, nrows: int | None) -> pd.DataFrame:
    """Full loads are cached as parquet (10-50x faster on reload)."""
    from .preprocess import PREP_VERSION
    if nrows:
        return _prepared(name, nrows)
    cache = C.ART_DIR / "cache" / f"{Path(name).stem}_prep{PREP_VERSION}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = _prepared(name)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df
