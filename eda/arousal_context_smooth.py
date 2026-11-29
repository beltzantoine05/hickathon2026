"""Context (sitting = date x source) structure of the s30 arousal score: is there between-sitting signal to borrow?"""
import numpy as np, pandas as pd
x = pd.read_parquet("data/parquet/x_test_final.parquet", columns=["id", "date", "source", "log_n_words"])
s = pd.read_csv("artifacts/submissions/s30_arousal_distil3.csv")
col = [c for c in s.columns if "aro" in c.lower()][0]
d = x.merge(s[["id", col]], on="id"); d["a"] = d[col]
d["g"] = d["source"].astype(str) + "|" + d["date"].astype(str)
sz = d.groupby("g")["a"].transform("size")
print("rows", len(d), "sittings", d.g.nunique(), "median size/row", sz.median())
for src, dd in d.groupby("source"):
    dd = dd.copy(); dd["a"] -= dd["a"].mean()
    gm = dd.groupby("g")["a"].transform("mean"); n = dd.groupby("g")["a"].transform("size")
    loo = (gm * n - dd["a"]) / (n - 1).replace(0, np.nan)
    ok = loo.notna()
    r = np.corrcoef(dd.a[ok], loo[ok])[0, 1]
    icc = dd.groupby("g")["a"].mean().var() / dd["a"].var()
    print(f"{src}: n={len(dd)} r(speech, LOO sitting mean)={r:.3f} between-share={icc:.3f}")
# shrink toward sitting mean (EB, LOO excluded not needed for prediction): candidate change size
d["a0"] = d.a - d.groupby("source").a.transform("mean")
gm = d.groupby("g").a0.transform("mean")
for lam in (0.2, 0.35, 0.5):
    c = d.a0 + lam * gm
    print(f"lam={lam}: corr with s30 {np.corrcoef(c, d.a0)[0,1]:.4f}")
