"""Text distillation for arousal: TF-IDF + Ridge trained to reproduce our label-free score from the words themselves.

Second "meaning-only" view of the delex score (s16 used GloVe means of the English translation; this one reads the
native words, one model per language). Trained on a 240k sample of the TRAIN speeches (a TF-IDF model this large
would copy its teacher on the rows it was fitted on, so it must not be fitted on the test rows it scores).
The teacher is hk.arousal_distil._base (composite_delex, "!" ignored in the UK/US records). No target is used.

The score is computed inside hk.preprocess.prepare_frame (column ``text_distil``), the only place where
clean_text is still available; NaN if the asset is missing. Model frozen in hk/assets/arousal_text.joblib.
Refit with ``python -m hk.arousal_text`` (~10 min).
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C

ASSET = C.ROOT / "hk" / "assets" / "arousal_text.joblib"
FRENCH = {"assemblee", "senat"}
N_TRAIN, ALPHA = 240_000, 3.0


def _vectorizers():
    from sklearn.feature_extraction.text import TfidfVectorizer
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300_000, sublinear_tf=True, dtype=np.float32)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_features=300_000,
                        sublinear_tf=True, dtype=np.float32)
    return w, c


def _design(m: dict, texts: pd.Series):
    from scipy.sparse import hstack
    return hstack([m["w"].transform(texts), m["c"].transform(texts)]).tocsr()


def predict_text(text: pd.Series, source: pd.Series | None, models: dict | None = None) -> np.ndarray:
    """Raw text-distilled score per speech (one model per language)."""
    models = models or load()
    fr = (source.astype(str).isin(FRENCH) if source is not None else pd.Series(False, index=text.index)).to_numpy()
    out = np.zeros(len(text))
    for lang, msk in (("fr", fr), ("en", ~fr)):
        if msk.any():
            out[msk] = models[lang]["ridge"].predict(_design(models[lang], text[msk].fillna("").astype(str)))
    return out


def fit() -> dict:
    """Fit on a train sample (teacher = our label-free delex score), freeze, report OOF-free sanity stats."""
    from sklearn.linear_model import Ridge
    from .arousal_distil import _base
    from .preprocess import prepare_frame
    raw = pd.read_parquet(C.DATA_DIR / "parquet" / "x_train_final.parquet").sample(N_TRAIN, random_state=0)
    txt = pd.read_parquet(C.DATA_DIR / "parquet" / "x_train_final_text.parquet").set_index("id")["clean_text"]
    raw["clean_text"] = txt.reindex(raw["id"]).to_numpy()
    text = raw["clean_text"].fillna("").astype(str).reset_index(drop=True)
    src = raw["source"].astype(str).reset_index(drop=True)
    df = prepare_frame(raw).reset_index(drop=True)
    b = _base(df)
    y = (b - b.mean()) / b.std()
    models = {}
    for lang in ("fr", "en"):
        msk = (src.isin(FRENCH) if lang == "fr" else ~src.isin(FRENCH)).to_numpy()
        w, c = _vectorizers()
        from scipy.sparse import hstack
        X = hstack([w.fit_transform(text[msk]), c.fit_transform(text[msk])]).tocsr()
        models[lang] = {"w": w, "c": c, "ridge": Ridge(alpha=ALPHA, solver="sag", max_iter=30, random_state=0).fit(X, y[msk])}
        print(f"{lang}: {msk.sum()} rows fitted", flush=True)
    # frozen z-stats of the score on the test speeches (features only)
    te = pd.read_parquet(C.DATA_DIR / "parquet" / "x_test_final.parquet", columns=["id", "source"])
    tt = pd.read_parquet(C.DATA_DIR / "parquet" / "x_test_final_text.parquet").set_index("id")["clean_text"]
    p = predict_text(pd.Series(tt.reindex(te["id"]).to_numpy()), te["source"], models)
    st = {"models": models, "z_text": (float(np.mean(p)), float(np.std(p)))}
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(st, ASSET, compress=3)
    load.cache_clear()
    print(f"z_text {st['z_text']} | asset {ASSET.stat().st_size / 1e6:.1f} MB")
    return st


@lru_cache(maxsize=1)
def _asset() -> dict:
    return joblib.load(ASSET)


def load() -> dict:
    """Frozen per-language models."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_text")
    return _asset()["models"]


load.cache_clear = _asset.cache_clear   # keep the lru_cache API used by fit()


def z_stats() -> tuple[float, float]:
    return tuple(_asset()["z_text"])


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
