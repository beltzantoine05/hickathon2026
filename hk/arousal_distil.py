"""Arousal recipe "delex_distil": half our arousal reference (composite_delex, s13), half its "meaning-only" version.

Hypothesis (ml-strategist round 9, eda/arousal_glove_nonlex.py): the target is likely a pretrained model reading
the text's meaning chunk by chunk. A LightGBM that sees only the 50 GloVe means (D family, English translation)
and is trained to reproduce z(delex) keeps the part of our score explained by meaning and smooths away
form-driven noise (a lone "!" in a 3-word speech). Mixing it 50/50 with delex gives meaning more weight.
No target is used: the LightGBM learns our own label-free score (a distillation).

Transcription fix: the UK and US official records almost never write "!" (< 1 % of speeches vs ~28 % in the
French chambers), so in those chambers exclamation_density is set to 0 before scoring (the rare "!" would
otherwise get a capped z of +4 out of noise).

  base  = composite_delex with "!" ignored where the record does not transcribe it
  score = 0.5 * z(base) + 0.5 * z(LightGBM_GloVe(50) -> z(base))

Model + statistics frozen in hk/assets/arousal_distil.joblib (fitted on the test features, no target).
Refit with ``python -m hk.arousal_distil``.
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .arousal_delex import score as delex_score

ASSET = C.ROOT / "hk" / "assets" / "arousal_distil.joblib"
GLOVE = [f"glove_mean_{i:02d}" for i in range(50)]
NO_EXCLAMATION = ("uk_commons", "us_congress")   # chambers whose transcription has "!" in < 1 % of speeches
WEIGHT = 0.5


def _base(df: pd.DataFrame) -> np.ndarray:
    d = df
    if "source" in df.columns and "exclamation_density" in df.columns:
        d = df.copy()
        d.loc[d["source"].astype(str).isin(NO_EXCLAMATION), "exclamation_density"] = 0.0
    return np.asarray(delex_score(d), dtype="float64")


def _glove(df: pd.DataFrame) -> np.ndarray:
    return df.reindex(columns=GLOVE).to_numpy(dtype="float64")


def fit() -> dict:
    """Fit the GloVe -> z(base) LightGBM on the test features (no target); report 5-fold OOF R2; freeze."""
    import lightgbm as lgb
    from sklearn.model_selection import KFold, cross_val_predict
    from .data import _prepared
    df = _prepared(C.TEST_FILE)
    b = _base(df)
    st = {"z_base": (float(np.nanmean(b)), float(np.nanstd(b)))}
    y = (b - st["z_base"][0]) / st["z_base"][1]
    X = _glove(df)
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=0)
    oof = cross_val_predict(lgb.LGBMRegressor(**params), X, y, cv=KFold(5, shuffle=True, random_state=0))
    model = lgb.LGBMRegressor(**params).fit(X, y)
    full = model.predict(X)
    print(f"R2 OOF {np.corrcoef(oof, y)[0, 1] ** 2:.3f} | in-sample {np.corrcoef(full, y)[0, 1] ** 2:.3f}")
    st["z_distil"] = (float(full.mean()), float(full.std()))
    st["model"] = model
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(st, ASSET)
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    """Frozen model + statistics (git-tracked asset)."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_distil")
    return joblib.load(ASSET)


def score(df: pd.DataFrame) -> np.ndarray:
    """Row-wise score (unitless) from the frozen model and statistics only."""
    st = load()
    zb = (_base(df) - st["z_base"][0]) / st["z_base"][1]
    zd = (st["model"].predict(_glove(df)) - st["z_distil"][0]) / st["z_distil"][1]
    return (1 - WEIGHT) * zb + WEIGHT * zd


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
