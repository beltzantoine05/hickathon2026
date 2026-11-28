"""Compare GloVe (family D) representations on proxy targets: raw, PCA, KMeans label, KMeans distances."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

D = [f"glove_mean_{i:02d}" for i in range(50)]
P = ["nrc_V_mean", "nrc_A_mean"]
df = pd.read_parquet("data/parquet/x_train_final.parquet", columns=["id", "source"] + D + P).sample(200_000, random_state=42)
txt = pd.read_parquet("data/parquet/x_train_final_text.parquet").set_index("id").loc[df.id, "clean_text"]
groups = pd.util.hash_pandas_object(txt.str.strip().str.lower(), index=False).values
src = df.source.astype("category").cat.codes.values


def cv_r2(X, y, cat=None):
    """3-fold GroupKFold R2 of a small LightGBM (fit-in-fold transforms are passed as callables)."""
    scores = []
    for tr, va in GroupKFold(3).split(X if not callable(X) else df, y, groups):
        Xtr, Xva = X(tr, va) if callable(X) else (X[tr], X[va])
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1)
        m.fit(Xtr, y[tr], categorical_feature=cat or "auto")
        p = m.predict(Xva)
        scores.append(1 - ((y[va] - p) ** 2).sum() / ((y[va] - y[va].mean()) ** 2).sum())
    return np.mean(scores)


G = df[D].values


def pca(k):
    def f(tr, va):
        sc = StandardScaler().fit(G[tr]); p = PCA(k, random_state=0).fit(sc.transform(G[tr]))
        return [np.c_[p.transform(sc.transform(G[i])), src[i]] for i in (tr, va)]
    return f


def km(k, mode):
    def f(tr, va):
        sc = StandardScaler().fit(G[tr]); m = MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096).fit(sc.transform(G[tr]))
        out = []
        for i in (tr, va):
            Z = sc.transform(G[i])
            out.append(np.c_[m.predict(Z), src[i]] if mode == "label" else np.c_[m.transform(Z), src[i]])
        return out
    return f


configs = {
    "source seule": lambda tr, va: (src[tr, None], src[va, None]),
    "D brut (50) + source": lambda tr, va: (np.c_[G[tr], src[tr]], np.c_[G[va], src[va]]),
    "ACP 5 + source": pca(5), "ACP 10 + source": pca(10), "ACP 20 + source": pca(20),
    "KMeans k=20 étiquette + source": km(20, "label"), "KMeans k=100 étiquette + source": km(100, "label"),
    "KMeans k=20 distances + source": km(20, "dist"),
}
rows = []
for name, X in configs.items():
    cat = [0, 1] if "étiquette" in name else None
    rows.append({"représentation": name, **{p: round(cv_r2(X, df[p].values, cat), 3) for p in P}})
    print(rows[-1], flush=True)
print(pd.DataFrame(rows).to_string(index=False))
