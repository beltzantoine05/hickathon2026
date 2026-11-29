"""Second-generation text distillation for arousal: same TF-IDF + Ridge as hk/arousal_text.py, but
  - trained on ALL train speeches (~870k instead of 240k), and
  - taught by the smoother s16 score (0.5 z(base) + 0.5 z(GloVe distillation), hk.arousal_distil.score) instead of
    the raw base score. s30 cannot be the teacher on train rows: its text view was fitted on those rows.
No target is used. Column ``text_distil2`` is computed in hk.preprocess.prepare_frame (NaN if the asset is missing).
Model frozen in hk/assets/arousal_text2.joblib. Refit with ``python -m hk.arousal_text2`` (~40 min).
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .arousal_text import ALPHA, FRENCH, _vectorizers, predict_text

ASSET = C.ROOT / "hk" / "assets" / "arousal_text2.joblib"


def fit() -> dict:
    """Fit on all train speeches (teacher = label-free s16 score), freeze models + z-stats on test features."""
    from scipy.sparse import hstack
    from sklearn.linear_model import Ridge
    from .arousal_distil import score as s16_score
    from .preprocess import prepare_frame
    raw = pd.read_parquet(C.DATA_DIR / "parquet" / "x_train_final.parquet")
    txt = pd.read_parquet(C.DATA_DIR / "parquet" / "x_train_final_text.parquet").set_index("id")["clean_text"]
    raw["clean_text"] = txt.reindex(raw["id"]).to_numpy()
    del txt
    text = raw["clean_text"].fillna("").astype(str).reset_index(drop=True)
    src = raw["source"].astype(str).reset_index(drop=True)
    t = np.asarray(s16_score(prepare_frame(raw).reset_index(drop=True)), dtype="float64")
    del raw
    y = (t - t.mean()) / t.std()
    print(f"teacher ready on {len(y)} rows", flush=True)
    models = {}
    for lang in ("fr", "en"):
        msk = (src.isin(FRENCH) if lang == "fr" else ~src.isin(FRENCH)).to_numpy()
        w, c = _vectorizers()
        X = hstack([w.fit_transform(text[msk]), c.fit_transform(text[msk])]).tocsr()
        models[lang] = {"w": w, "c": c, "ridge": Ridge(alpha=ALPHA, solver="sag", max_iter=30, random_state=0).fit(X, y[msk])}
        del X
        print(f"{lang}: {msk.sum()} rows fitted", flush=True)
    te = pd.read_parquet(C.DATA_DIR / "parquet" / "x_test_final.parquet", columns=["id", "source"])
    tt = pd.read_parquet(C.DATA_DIR / "parquet" / "x_test_final_text.parquet").set_index("id")["clean_text"]
    p = predict_text(pd.Series(tt.reindex(te["id"]).to_numpy()), te["source"], models)
    st = {"models": models, "z_text": (float(np.mean(p)), float(np.std(p)))}
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(st, ASSET, compress=3)
    _asset.cache_clear()
    print(f"z_text {st['z_text']} | asset {ASSET.stat().st_size / 1e6:.1f} MB")
    return st


@lru_cache(maxsize=1)
def _asset() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_text2")
    return joblib.load(ASSET)


def load() -> dict:
    return _asset()["models"]


def z_stats() -> tuple[float, float]:
    return tuple(_asset()["z_text"])


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
