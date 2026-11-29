"""Label-free auxiliary models trained on a TRAIN sample (provided variables only, never the target), applied to the test,
then evaluated by projection on LB-implied correlations (basis of eda/noglove_tuning.py + s13 = score6 at 0.56/0.958).

Variants: a A+F+G -> score6 | b H+A -> score6 | c all but B/own_*/vader_f -> score6 | d B+D+G+H -> own_V_s (French rows)
| e TF-IDF ridge on clean_text -> score6.   Usage: python -m eda.aux_models [n_train]
"""
import os, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from hk import config as C
from hk.data import _load
from hk.unsup import RECIPES
from hk import valence_nrc as V
from hk.preprocess import GLOVE

CACHE = Path(os.environ.get("AUX_CACHE", "/tmp"))
zs = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
PARQ = C.DATA_DIR / "parquet"


def cols(df, *prefixes):
    """Numeric columns of ``df`` starting with one of the prefixes."""
    return [c for c in df.columns if c.startswith(prefixes) and pd.api.types.is_numeric_dtype(df[c])]


def feature_groups(df):
    """Feature groups guessed from prefixes (A = generic style/punctuation, B = nrc_*, D = GloVe, F = native_*, G = en_*, H = ctx_*)."""
    skip = ("nrc_", "own_", "vader_f", "native_", "en_", "ctx_", "glove_", "hot_", "text_", "dup_")
    A = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not c.startswith(skip) and c not in ("id", "glove_missing")]
    allc = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "id" and not c.startswith(("nrc_", "own_", "vader_f"))]
    return {"A": A, "B": cols(df, "nrc_"), "D": GLOVE, "F": cols(df, "native_"), "G": cols(df, "en_"), "H": cols(df, "ctx_"), "C": allc}


def train_frame(n):
    """Random ``n`` train speeches preprocessed like the test; ``clean_text`` re-attached for TF-IDF (cached)."""
    f = CACHE / f"aux_train_{n}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    from hk.preprocess import prepare_frame
    tr = pd.read_parquet(PARQ / "x_train_final.parquet").sample(n, random_state=1).reset_index(drop=True)
    txt = pd.read_parquet(PARQ / "x_train_final_text.parquet").set_index("id")["clean_text"].reindex(tr["id"]).to_numpy()
    tr["clean_text"] = txt
    out = prepare_frame(tr); out["clean_text"] = txt
    out.to_pickle(f)
    return out


def lgb_model():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, min_child_samples=50, verbose=-1, random_state=0, n_jobs=8)


def split(n, frac=0.8):
    """Train / hold-out index split of the train sample."""
    k = int(n * frac); return np.arange(k), np.arange(k, n)


def fit_tab(tr, te, y, feats, rows=None):
    """LightGBM on ``feats`` -> prediction on test and R2 on a hold-out slice of the train sample."""
    X = tr[feats].to_numpy(float); Xt = te[feats].to_numpy(float)
    ok = np.isfinite(y) & (rows if rows is not None else True)
    a, b = split(len(tr)); a = a[ok[a]]; b = b[ok[b]]
    m = lgb_model().fit(X[a], y[a])
    r2 = np.corrcoef(m.predict(X[b]), y[b])[0, 1] ** 2
    m = lgb_model().fit(X[ok], y[ok])
    return m.predict(Xt), r2


def fit_tfidf(tr, te_text, y):
    """TF-IDF (fit on the train sample only) + ridge -> prediction on test and hold-out R2."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    a, b = split(len(tr)); txt = tr["clean_text"].fillna("")
    tv = TfidfVectorizer(min_df=5, max_features=100000, sublinear_tf=True, ngram_range=(1, 2)).fit(txt)
    X = tv.transform(txt)
    r2 = np.corrcoef(Ridge(alpha=3.0).fit(X[a], y[a]).predict(X[b]), y[b])[0, 1] ** 2
    m = Ridge(alpha=3.0).fit(X, y)
    return m.predict(tv.transform(te_text.fillna(""))), r2


def make_basis(df):
    """Recipes + LB-implied correlations (as in eda/noglove_tuning.py) plus s13 = score6 (0.56/0.958)."""
    R = RECIPES["valence"]
    b = {"nrc_raw": (R["nrc_raw"](df), 0.411), "lex_glove": (R["lex_glove"](df), 0.441), "eb_mom": (R["eb_mom"](df), 0.4175),
         "negint": (R["negint"](df), 0.459), "s09": (R["negint_glove_fr"](df), 0.50 / 0.958), "s10": (V.score2(df), 0.54 / 0.958),
         "s11": (V.score3(df), 0.52 / 0.958), "s13": (V.score6(df), 0.56 / 0.958)}
    Rm = np.column_stack([zs(v) for v, _ in b.values()]); cv = np.array([c for _, c in b.values()])
    Sig = np.corrcoef(Rm, rowvar=False); w = np.linalg.solve(Sig, cv)
    combo = Rm @ w; best = np.sqrt(cv @ w)
    return (lambda x: np.corrcoef(x, combo)[0, 1] * best), b["s13"][0]


def main(n):
    te = _load(C.TEST_FILE, None); tr = train_frame(n)
    te_text = pd.read_parquet(PARQ / "x_test_final_text.parquet").set_index("id")["clean_text"].reindex(te["id"])
    pred, s6 = make_basis(te); s6z = zs(s6)
    g = feature_groups(tr); y6 = zs(V.score6(tr))
    fr_tr = tr["source"].astype(str).isin(V.FRENCH).to_numpy()
    outs = {}
    outs["a A+F+G"] = fit_tab(tr, te, y6, g["A"] + g["F"] + g["G"])
    outs["b H+A"] = fit_tab(tr, te, y6, g["H"] + g["A"])
    outs["c all-B-own"] = fit_tab(tr, te, y6, g["C"])
    outs["d own_V_s FR"] = fit_tab(tr, te, tr["own_V_s"].to_numpy(float), g["B"] + g["D"] + g["G"] + g["H"], rows=fr_tr)
    outs["e tfidf"] = fit_tfidf(tr, te_text, y6)
    print(f"n_train={n}; score6 predictable part {pred(s6z):.3f}; features A/F/G/H/C: " + "/".join(str(len(g[k])) for k in "AFGHC"))
    print(f"{'variante':14s} R2_ho corr_test  Sp_s6 | pred w=.25  w=.5  w=1")
    for k, (p, r2) in outs.items():
        z = zs(p); sp = pd.Series(z).corr(pd.Series(s6z), method="spearman")
        mix = [pred((1 - w) * s6z + w * z) for w in (0.25, 0.5, 1.0)]
        print(f"{k:14s} {r2:.3f}  {np.corrcoef(z, s6z)[0,1]:.3f}  {sp:.3f} | " + "  ".join(f"{m:.3f}" for m in mix))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000)
