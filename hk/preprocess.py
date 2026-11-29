"""Preprocessing for the parliamentary-speech data (families A and D).

Two layers:
  * ``prepare_frame(df)``: applied right after loading any raw file (train, test or the
    10k-row assessment file). Row-wise text/date parsing plus a lookup in frozen statistics.
    It removes ``clean_text`` at the end to keep memory low.
  * ``fit_stats()``: target-free statistics (per-source means, GloVe centroids, a
    lexicon ridge, KMeans centres, duplicate counts), fitted ONCE on train + test features
    and frozen in ``artifacts/preprocess/text_stats.joblib``. They never see the target,
    so fitting them outside the CV folds does not leak; inference only loads them.

Rebuild the statistics with: ``python -m hk.preprocess``.
"""
from __future__ import annotations

import re
import sys
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C

# Light frozen statistics, tracked in git so a fresh clone can run the live assessment.
STATS_PATH = C.ROOT / "hk" / "assets" / "text_stats.joblib"
# Duplicate counts (1M entries, analysis only: dup_count is excluded from the features) stay out of git.
DUP_PATH = C.ART_DIR / "preprocess" / "dup_counts.joblib"
STATS_VERSION = 1
PREP_VERSION = "6n"   # 6n: + text_distil2 (arousal s32); 5n: + text_distil (arousal s30); 3n: + hot_share (arousal) next to own_V_* / vader_f   # bump when prepare_frame adds columns (invalidates artifacts/cache)
GLOVE = [f"glove_mean_{i:02d}" for i in range(50)]
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
FRENCH = {"assemblee", "senat"}
# Family-A columns whose meaning depends on the chamber -> z-scored within source.
A_SOURCE_Z = ["exclamation_density", "question_density", "uppercase_word_fraction", "period_density",
              "quotation_density", "log_n_words", "negation_word_fraction", "comma_density"]
# Recurrent procedural formulas (FR + EN), matched on lower-cased text.
PROCEDURAL_RE = re.compile(
    r"avis (du gouvernement|de la commission)|la parole est [àa]|\b(d[ée])?favorable\b|il est d[ée]fendu"
    r"|amendement|give way|absence of a quorum|i yield|unanimous consent|the question is|point of order"
    r"|the clerk will|i reserve the balance|without objection|order, order"
)
PROCEDURAL_MAX_WORDS = 25
N_CLUSTERS = 20


# ---------------------------------------------------------------- row-wise helpers
def text_key(text: pd.Series) -> pd.Series:
    """Normalized text (lower case, collapsed whitespace) -> 64-bit hash. Identical speeches share a key."""
    norm = text.fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    return pd.Series(pd.util.hash_pandas_object(norm, index=False).to_numpy().astype("int64"), index=text.index)


def glove_matrix(df: pd.DataFrame) -> np.ndarray:
    """GloVe block as float64 with all-zero rows (no known English word) set to NaN."""
    g = df[GLOVE].to_numpy(dtype="float64", copy=True)
    g[np.abs(g).sum(axis=1) == 0] = np.nan
    return g


def _clean_directions(g: np.ndarray, mu: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Remove the mean and the dominant common direction, then L2-normalize ("all-but-the-top")."""
    z = g - mu
    z = z - np.outer(z @ top, top)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- frozen statistics
def fit_stats() -> dict:
    """Fit target-free statistics on train + test features and save them."""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.linear_model import RidgeCV

    d = C.DATA_DIR / "parquet"
    cols = ["id", "source", "date", *GLOVE, *A_SOURCE_Z, "nrc_V_mean", "nrc_A_mean"]
    frames = []
    for name in ("x_train_final", "x_test_final"):
        f = pd.read_parquet(d / f"{name}.parquet", columns=cols)
        txt = pd.read_parquet(d / f"{name}_text.parquet").set_index("id")["clean_text"]
        f["text_group"] = text_key(txt.reindex(f["id"]).reset_index(drop=True)).to_numpy()
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(C.SEED)
    st: dict = {"version": STATS_VERSION}

    dup_counts = df["text_group"].value_counts()
    st["src_mean"] = df.groupby("source")[A_SOURCE_Z].mean()
    st["src_std"] = df.groupby("source")[A_SOURCE_Z].std().replace(0, 1)
    st["src_min_year"] = pd.to_datetime(df["date"], errors="coerce").dt.year.groupby(df["source"]).min()

    g = glove_matrix(df)
    ok = ~np.isnan(g).any(axis=1)
    mu = np.nanmean(g, axis=0)
    sub = g[ok][rng.choice(ok.sum(), min(300_000, ok.sum()), replace=False)]
    top = np.linalg.svd(sub - mu, full_matrices=False)[2][0]
    st["glove_mu"], st["glove_top"] = mu, top
    gc = np.full_like(g, np.nan)
    gc[ok] = _clean_directions(g[ok], mu, top)

    def centroid(mask):
        c = np.nanmean(gc[mask & ok], axis=0)
        return c / max(np.linalg.norm(c), 1e-9)

    st["src_centroid"] = {s: centroid((df["source"] == s).to_numpy()) for s in SOURCES}
    year = pd.to_datetime(df["date"], errors="coerce").dt.year.to_numpy()
    st["src_year_centroid"] = {(s, int(y)): centroid((df["source"].to_numpy() == s) & (year == y))
                               for s in SOURCES for y in np.unique(year[(df["source"].to_numpy() == s) & ~np.isnan(year)])}
    frequent = df["text_group"].map(dup_counts).to_numpy() >= 10
    st["procedural_centroid"] = centroid(frequent)

    idx = rng.choice(np.flatnonzero(ok), min(300_000, ok.sum()), replace=False)
    st["lexicon_ridge"] = {t: RidgeCV(alphas=np.logspace(-2, 3, 6)).fit(g[idx], df[t].to_numpy()[idx])
                           for t in ("nrc_V_mean", "nrc_A_mean")}
    st["kmeans"] = MiniBatchKMeans(N_CLUSTERS, random_state=C.SEED, n_init=3, batch_size=8192).fit(gc[idx])

    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(st, STATS_PATH)
    DUP_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dup_counts, DUP_PATH)
    load_stats.cache_clear()
    load_dup_counts.cache_clear()
    return st


@lru_cache(maxsize=1)
def load_stats() -> dict:
    """Frozen statistics. Refitted only if the file is missing/outdated AND the full data is available."""
    if STATS_PATH.exists():
        st = joblib.load(STATS_PATH)
        if st.get("version") == STATS_VERSION:
            return st
    if not (C.DATA_DIR / "parquet" / "x_train_final.parquet").exists():
        raise FileNotFoundError(f"{STATS_PATH} missing and no data/parquet to refit it: restore it from git.")
    return fit_stats()


@lru_cache(maxsize=1)
def load_dup_counts():
    """Text-hash -> number of copies in train + test, or None if not computed (inference does not need it)."""
    return joblib.load(DUP_PATH) if DUP_PATH.exists() else None


# ---------------------------------------------------------------- applied at load time
def add_own_nrc(df: pd.DataFrame) -> pd.DataFrame:
    """Our own NRC v2 valence on the raw text (hk/nrc.py), two variants:
    _p = plain (organizers' word list, clause-level negation), _f = courtesy/procedure words filtered out.
    Skipped (NaN) if the lexicon files are not downloaded."""
    from . import nrc
    try:
        nrc.lexicons()
    except FileNotFoundError:
        import sys   # silent fallback would change the valence recipes (corr ~0.94 with the real ones): make it visible
        print("WARNING hk.preprocess: NRC VAD lexicons missing (data/external) -> own_V_* / vader_f = NaN, "
              "valence recipes using them degrade. Run: python -m hk.nrc download", file=sys.stderr)
        for c in ("own_V_p", "own_n_p", "own_V_f", "own_n_f", "own_V_s", "own_n_s", "vader_f", "own_V_c", "own_n_c"):
            df[c] = np.nan
        return df
    p = nrc.score_frame(df, skip_courtesy=False)
    f = nrc.score_frame(df, skip_courtesy=True)
    df["own_V_p"], df["own_n_p"] = p["own_V"].astype("float32"), p["own_n"].astype("float32")
    df["own_V_f"], df["own_n_f"] = f["own_V"].astype("float32"), f["own_n"].astype("float32")
    # French original text, lexicon matched by Snowball stem (NLTK): ~2x coverage
    st = nrc.score_frame(df, skip_courtesy=False, fr_stem=True)
    df["own_V_s"], df["own_n_s"] = st["own_V"].astype("float32"), st["own_n"].astype("float32")
    # VADER (NLTK, rule-based) compound on English speeches, courtesy/procedure words removed from its lexicon
    df["vader_f"] = nrc.vader_frame(df).astype("float32")
    # English measure with the extended register list C+ (thanks/praise formulas, titles, floor procedure)
    cp = nrc.score_frame(df, skip_courtesy=True, extra_skip=frozenset(nrc.COURTESY_PLUS))
    df["own_V_c"], df["own_n_c"] = cp["own_V"].astype("float32"), cp["own_n"].astype("float32")
    return df



def attach_text(df: pd.DataFrame, file_name: str) -> pd.DataFrame:
    """Parquet files store the text apart (``<stem>_text.parquet``): merge it back by id."""
    if "clean_text" in df.columns:
        return df
    path = (C.DATA_DIR / file_name).with_name(C.DATA_DIR.joinpath(file_name).stem + "_text.parquet")
    if path.exists() and "id" in df.columns:
        txt = pd.read_parquet(path).set_index("id")["clean_text"]
        df["clean_text"] = txt.reindex(df["id"]).to_numpy()
    return df


def _text_distil(text: pd.Series, source: pd.Series | None, gen: int = 1) -> np.ndarray:
    """Arousal text distillation (gen 1: hk/arousal_text.py, gen 2: hk/arousal_text2.py); NaN + warning if
    unavailable, so other recipes never break. Gen 2 is optional: silently NaN when its asset is absent."""
    from .arousal_text import predict_text
    try:
        if gen == 2:
            from . import arousal_text2 as t2
            if not t2.ASSET.exists():
                return np.full(len(text), np.nan, dtype="float32")
            return predict_text(text, source, t2.load()).astype("float32")
        return predict_text(text, source).astype("float32")
    except Exception as e:  # missing asset, version mismatch...
        print(f"WARNING: text_distil unavailable ({type(e).__name__}: {e}); arousal delex_distil3 falls back to s16",
              file=sys.stderr)
        return np.full(len(text), np.nan, dtype="float32")


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise preprocessing of a raw frame; drops ``clean_text`` once text features are extracted."""
    df = df.copy()
    st = load_stats()
    # --- date -> calendar features
    dt = pd.to_datetime(df["date"].astype(str), errors="coerce")
    # year read from the string so malformed dates such as "2015-00-26" keep their year
    df["year"] = pd.to_numeric(df["date"].astype(str).str[:4], errors="coerce").astype("float32")
    df["month"] = dt.dt.month.astype("float32")
    df["weekday"] = dt.dt.weekday.astype("float32")
    df["year_rel"] = (df["year"] - df["source"].astype(str).map(st["src_min_year"])).astype("float32")
    # Assemblée transcripts stop tagging interruptions in 2013 (format change, not behaviour).
    df["an_post2013"] = ((df["source"].astype(str) == "assemblee") & (df["year"] >= 2013)).astype("int8")
    df["is_french"] = df["source"].astype(str).isin(FRENCH).astype("int8")
    # --- text -> duplicate / procedural features
    if "clean_text" in df.columns:
        text = df["clean_text"].fillna("").astype(str)
        df["text_group"] = text_key(text)
        dup = load_dup_counts()
        df["dup_count"] = (df["text_group"].map(dup).fillna(1) if dup is not None
                           else pd.Series(1, index=df.index)).astype("float32")
        n_words = np.expm1(df["log_n_words"])
        df["is_procedural"] = (text.str.lower().str.contains(PROCEDURAL_RE) & (n_words <= PROCEDURAL_MAX_WORDS)).astype("int8")
        from .hot_emotions import hot_share   # NRC EmoLex hot emotions; NaN if the (non-redistributable) lexicon is absent
        df["hot_share"] = hot_share(text, df["source"] if "source" in df.columns else None).astype("float32")
        df["text_distil"] = _text_distil(text, df["source"] if "source" in df.columns else None)
        df["text_distil2"] = _text_distil(text, df["source"] if "source" in df.columns else None, gen=2)
        df = add_own_nrc(df)
        df = df.drop(columns="clean_text")
    # --- GloVe: all-zero vector = missing measurement, not a neutral speech
    g = df[GLOVE].to_numpy(dtype="float32")
    missing = np.abs(g).sum(axis=1) == 0
    df["glove_missing"] = missing.astype("int8")
    df.loc[missing, GLOVE] = np.nan
    return df


if __name__ == "__main__":
    s = fit_stats()
    print(f"==> {STATS_PATH}  ({len(s['src_year_centroid'])} source-year centroids) + {DUP_PATH}")
