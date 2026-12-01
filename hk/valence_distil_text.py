"""Valence: second distillation, from the TEXT (TF-IDF word 1-2 grams + ridge), and the two-distillation recipe.

s24 showed that distilling our score through the GloVe "meaning" removes noise shared by all our lexicon recipes
(+0.02 on the LB although the projection predicted -0.002). This module distils the same base score through another
view of the speech: the words of the ORIGINAL text. Trained once on 300 000 TRAIN speeches (TF-IDF vocabulary and
ridge fitted on the train only, target = our own base score, never the competition target), applied to the test.

  score = 0.6 * z(base) + 0.2 * z(GloVe distillation) + 0.2 * z(text distillation)

Frozen in hk/assets/valence_distil_text.joblib. Refit: python -m hk.valence_distil_text
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C

ASSET = C.ROOT / "hk" / "assets" / "valence_distil_text.joblib"
W_BASE, W_GLOVE, W_TEXT = 0.6, 0.2, 0.2


def fit() -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from .valence_distil import _base, _train_frame
    tr = _train_frame()                              # same 300k train speeches as the GloVe distillation
    txt = pd.read_parquet(C.DATA_DIR / "parquet" / "x_train_final_text.parquet").set_index("id")["clean_text"]
    texts = txt.reindex(tr["id"]).fillna("").astype(str).to_numpy()
    b = _base(tr)
    zb = (b - np.nanmean(b)) / np.nanstd(b)
    tv = TfidfVectorizer(min_df=5, max_features=100_000, sublinear_tf=True, ngram_range=(1, 2), dtype=np.float32)
    X = tv.fit_transform(texts)
    model = Ridge(alpha=3.0).fit(X, zb)
    from .data import _load
    te = _load(C.TEST_FILE, None)
    tt = pd.read_parquet(C.DATA_DIR / "parquet" / "x_test_final_text.parquet").set_index("id")["clean_text"]
    pt = model.predict(tv.transform(tt.reindex(te["id"]).fillna("").astype(str).to_numpy()))
    bt = _base(te)
    print(f"share of the test base score explained by the text (out-of-sample R²): {np.corrcoef(pt, bt)[0, 1] ** 2:.3f}")
    st = {"vectorizer": tv, "model": model, "z_text": (float(pt.mean()), float(pt.std()))}
    joblib.dump(st, ASSET, compress=3)
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.valence_distil_text")
    return joblib.load(ASSET)


def text_distil(df: pd.DataFrame) -> np.ndarray:
    """Standardized text-distilled score; needs the raw text (clean_text, or the parquet text file for the test)."""
    st = load()
    if "clean_text" in df:
        texts = df["clean_text"].fillna("").astype(str).to_numpy()
    else:
        tt = pd.read_parquet(C.DATA_DIR / "parquet" / "x_test_final_text.parquet").set_index("id")["clean_text"]
        texts = tt.reindex(df["id"]).fillna("").astype(str).to_numpy()
    p = st["model"].predict(st["vectorizer"].transform(texts))
    return (p - st["z_text"][0]) / st["z_text"][1]


def score(df: pd.DataFrame, weights: tuple = (W_BASE, W_GLOVE, W_TEXT)) -> np.ndarray:
    from .preprocess import GLOVE
    from .valence_distil import load as load_glove, _base
    dg = load_glove()
    zb = (_base(df) - dg["z_base"][0]) / dg["z_base"][1]
    zg = (dg["model"].predict(df[GLOVE].to_numpy(dtype="float64")) - dg["z_distil"][0]) / dg["z_distil"][1]
    wb, wg, wt = weights
    return wb * zb + wg * zg + wt * text_distil(df)


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
