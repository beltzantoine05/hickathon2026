"""Valence recipe "distil": half our valence reference (fr2_noglove_t = s13), half its "meaning-only" version.

Idea (first used for arousal, +0.03 there): a LightGBM that sees ONLY the 50 GloVe means (overall meaning
of the English translation) and is trained to reproduce z(fr2_noglove_t) keeps the part of our score explained by
meaning and smooths word-level noise. No target is used: the model learns our own label-free score.

Difference with the arousal version: the model is trained on 300 000 TRAIN speeches (other rows than the test) and
applied to the test, so it cannot memorize the test rows it smooths (in-sample prediction would copy their noise).
The same frozen model serves the submission and the live assessment.

  score = 0.5 * z(base) + 0.5 * z(LightGBM_GloVe(50) -> z(base))
Auxiliary models trained on the provided features without the target were confirmed as allowed by the organisers.
Refit with ``python -m hk.valence_distil`` (frozen in hk/assets/valence_distil.joblib).
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .preprocess import GLOVE

ASSET = C.ROOT / "hk" / "assets" / "valence_distil.joblib"
WEIGHT = 0.5
N_TRAIN = 300_000


def _base(df: pd.DataFrame) -> np.ndarray:
    from .valence_nrc import score6
    return np.asarray(score6(df), dtype="float64")


def _train_frame() -> pd.DataFrame:
    """Random 300k train speeches, preprocessed exactly like the test (text re-attached, own NRC / VADER columns)."""
    from .preprocess import prepare_frame
    d = C.DATA_DIR / "parquet"
    tr = pd.read_parquet(d / "x_train_final.parquet").sample(N_TRAIN, random_state=0)
    txt = pd.read_parquet(d / "x_train_final_text.parquet").set_index("id")["clean_text"]
    tr["clean_text"] = txt.reindex(tr["id"]).to_numpy()
    return prepare_frame(tr.reset_index(drop=True))


def fit() -> dict:
    import lightgbm as lgb
    tr = _train_frame()
    b = _base(tr)
    st = {"z_base": (float(np.nanmean(b)), float(np.nanstd(b)))}
    y = (b - st["z_base"][0]) / st["z_base"][1]
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, verbose=-1, random_state=0)
    model.fit(tr[GLOVE].to_numpy(dtype="float64"), y)
    from .data import _load
    te = _load(C.TEST_FILE, None)
    pt = model.predict(te[GLOVE].to_numpy(dtype="float64"))
    bt = (_base(te) - st["z_base"][0]) / st["z_base"][1]
    print(f"share of the test base score explained by GloVe meaning (out-of-sample R²): {np.corrcoef(pt, bt)[0, 1] ** 2:.3f}")
    st["z_distil"] = (float(pt.mean()), float(pt.std()))
    st["model"] = model
    joblib.dump(st, ASSET, compress=3)
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.valence_distil")
    return joblib.load(ASSET)


def score(df: pd.DataFrame, weight: float = WEIGHT) -> np.ndarray:
    st = load()
    zb = (_base(df) - st["z_base"][0]) / st["z_base"][1]
    zd = (st["model"].predict(df[GLOVE].to_numpy(dtype="float64")) - st["z_distil"][0]) / st["z_distil"][1]
    return (1 - weight) * zb + weight * zd


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
