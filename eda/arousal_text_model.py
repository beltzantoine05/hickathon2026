"""Prototype: distil the arousal proxy (composite_delex) into a TF-IDF + Ridge text model, per language.

Out-of-fold predictions keep the text-explainable part of the proxy and average out its noise.
No target is used; no pretrained model. GroupKFold on normalised text so duplicates never straddle folds.
Run: .venv/bin/python eda/arousal_text_model.py [n_train_rows]
"""
from __future__ import annotations

import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

sys.path.insert(0, ".")
from hk import config as C                       # noqa: E402
from hk.arousal_delex import score                # noqa: E402
from hk.data import _prepared                     # noqa: E402
from hk.preprocess import text_key                # noqa: E402

FRENCH = {"assemblee", "senat"}
N_FOLDS, ALPHA = 5, 3.0
OUT = C.ROOT / "hk" / "assets" / "arousal_text_proto.joblib"


def load_proxy(n: int) -> pd.DataFrame:
    """Subsampled train frame with text, source, language and proxy z-score."""
    df = _prepared("parquet/x_train_final.parquet")
    txt = pd.read_parquet(C.ROOT / "data/parquet/x_train_final_text.parquet").set_index("id")["clean_text"]
    out = pd.DataFrame({"id": df["id"].to_numpy(), "source": df["source"].astype(str).to_numpy(),
                        "proxy": score(df), "nrc": df["nrc_A_mean"].to_numpy(float)})
    out["text"] = txt.reindex(out["id"]).to_numpy()
    out = out.dropna(subset=["text"]).sample(min(n, len(out)), random_state=0).reset_index(drop=True)
    out["lang"] = out["source"].isin(FRENCH).map({True: "fr", False: "en"})
    out["proxy"] = (out["proxy"] - out["proxy"].mean()) / out["proxy"].std()
    return out


def make_vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    """Word 1-2 grams and char_wb 3-5 grams, sublinear tf."""
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300_000, sublinear_tf=True, dtype=np.float32)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_features=300_000,
                        sublinear_tf=True, dtype=np.float32)
    return w, c


def fit_lang(texts: pd.Series, y: np.ndarray) -> dict:
    """Fit vectorizers + Ridge on one language."""
    w, c = make_vectorizers()
    X = hstack([w.fit_transform(texts), c.fit_transform(texts)]).tocsr()
    return {"w": w, "c": c, "ridge": Ridge(alpha=ALPHA, solver="sag", max_iter=30, random_state=0).fit(X, y)}


def predict_lang(m: dict, texts: pd.Series) -> np.ndarray:
    """Predict with a fitted language model."""
    return m["ridge"].predict(hstack([m["w"].transform(texts), m["c"].transform(texts)]).tocsr())


def oof(df: pd.DataFrame) -> np.ndarray:
    """Grouped out-of-fold predictions, one model per language."""
    pred = np.zeros(len(df))
    groups = text_key(df["text"]).to_numpy()
    for lang in ("fr", "en"):
        idx = np.where(df["lang"] == lang)[0]
        for k, (a, b) in enumerate(GroupKFold(N_FOLDS).split(idx, groups=groups[idx])):
            m = fit_lang(df["text"].iloc[idx[a]], df["proxy"].to_numpy()[idx[a]])
            pred[idx[b]] = predict_lang(m, df["text"].iloc[idx[b]])
            print(f"{lang} fold {k} done", flush=True)
    return pred


def top_ngrams(m: dict, k: int = 12) -> tuple[list, list]:
    """Most positive / negative word n-grams (word block is first in the stacked design)."""
    names = np.array(m["w"].get_feature_names_out())
    coef = m["ridge"].coef_[: len(names)]
    o = np.argsort(coef)
    return list(names[o[-k:][::-1]]), list(names[o[:k]])


def report(df: pd.DataFrame, p: np.ndarray) -> None:
    """Print OOF quality, correlations and chamber means."""
    y = df["proxy"].to_numpy()
    r2 = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    print(f"OOF overall R2={r2(y, p):.3f} spearman={spearmanr(y, p)[0]:.3f}")
    for s, g in df.groupby("source"):
        i = g.index.to_numpy()
        print(f"  {s:12s} R2={r2(y[i], p[i]):.3f} sp={spearmanr(y[i], p[i])[0]:.3f}")
    print(f"spearman(oof, s_proxy)={spearmanr(p, y)[0]:.3f}  spearman(oof, nrc_A_mean)={spearmanr(p, df['nrc'], nan_policy='omit')[0]:.3f}"
          f"  spearman(proxy, nrc)={spearmanr(y, df['nrc'], nan_policy='omit')[0]:.3f}")
    pz = p.copy()
    for s in df["source"].unique():
        i = (df["source"] == s).to_numpy()
        pz[i] = (p[i] - p[i].mean()) / p[i].std()
    print("chamber means raw oof:", df.assign(p=p).groupby("source")["p"].mean().round(2).to_dict())
    print("chamber means proxy  :", df.groupby("source")["proxy"].mean().round(2).to_dict())


def main(n: int) -> None:
    """Full prototype: OOF, report, final fit, live timing on the 10k sample."""
    df = load_proxy(n)
    t0 = time.time()
    p = oof(df)
    print(f"oof time {time.time() - t0:.0f}s")
    report(df, p)
    t0 = time.time()
    models = {l: fit_lang(df.loc[df.lang == l, "text"], df.loc[df.lang == l, "proxy"].to_numpy()) for l in ("fr", "en")}
    print(f"final fit time {time.time() - t0:.0f}s")
    for l, m in models.items():
        pos, neg = top_ngrams(m)
        print(f"[{l}] +", ", ".join(pos), "\n[{}] -".format(l), ", ".join(neg))
    joblib.dump(models, OUT, compress=3)
    print(f"model size {OUT.stat().st_size / 1e6:.1f} MB")
    s = pd.read_csv(C.ROOT / "data/sample_x_test.csv")
    t0 = time.time()
    fr = s["source"].isin(FRENCH).to_numpy()
    out = np.zeros(len(s))
    for l, msk in (("fr", fr), ("en", ~fr)):
        out[msk] = predict_lang(models[l], s.loc[msk, "clean_text"].fillna(""))
    print(f"inference on {len(s)} rows: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 240_000)
