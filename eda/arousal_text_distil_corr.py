"""Correlations z(delex) / z(GloVe distil) / z(TF-IDF text distil) on a test sample + implied-CCC projections."""
import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from hk import config as C
from hk.data import _prepared
from hk import arousal_distil as AD
import joblib

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
FR = {"assemblee", "senat"}
df = _prepared(C.TEST_FILE).sample(N, random_state=0).reset_index(drop=True)
txt = pd.read_parquet(C.ROOT / "data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"]
df["clean_text"] = txt.reindex(df["id"]).fillna("").to_numpy()
st = AD.load()
zb = (AD._base(df) - st["z_base"][0]) / st["z_base"][1]
zg = st["model"].predict(AD._glove(df)); zg = (zg - st["z_distil"][0]) / st["z_distil"][1]
m = joblib.load(C.ROOT / "hk/assets/arousal_text_proto.joblib")
from eda.arousal_text_model import predict_lang
fr = df["source"].astype(str).isin(FR).to_numpy(); zt = np.zeros(N)
t0 = time.time()
for l, k in (("fr", fr), ("en", ~fr)): zt[k] = predict_lang(m[l], df.loc[k, "clean_text"])
print(f"text proto predict {N} rows {time.time()-t0:.1f}s  empty texts {(df.clean_text=='').mean():.3%}")
zt = (zt - zt.mean()) / zt.std()
R = np.corrcoef([zb, zg, zt]); print("corr b,g,t:\n", R.round(3))
for s in sorted(df.source.astype(str).unique()):
    k = (df.source.astype(str) == s).to_numpy(); print(f"  {s:12s} r(b,t)={np.corrcoef(zb[k],zt[k])[0,1]:.3f} r(g,t)={np.corrcoef(zg[k],zt[k])[0,1]:.3f}")
cb = 0.46; w16 = np.array([.5, .5, 0])
cg = 2 * 0.49 * np.sqrt(w16 @ R @ w16) - cb
print(f"implied c_glove={cg:.3f} ({cg/cb:.2f}x delex)")
def proj(w, c): w = np.array(w); return w @ c / np.sqrt(w @ R @ w)
for mult in (0.95, 1.05, 1.10):
    c = np.array([cb, cg, mult * cb])
    print(f"text={mult:.2f}x: A={proj([.5,.5,0],c):.3f} B={proj([1/3]*3,c):.3f} C={proj([0,.5,.5],c):.3f}")
# Monte Carlo: LB rounding (+-0.005) on 0.46/0.49, text multiplier ~ U(0.90,1.15), new-sub LB noise sd 0.01
rng = np.random.default_rng(0); K = 20000; gB = []; gC = []
for _ in range(K):
    b = cb + rng.uniform(-.005, .005); s = 0.49 + rng.uniform(-.005, .005)
    g = 2 * s * np.sqrt(w16 @ R @ w16) - b; c = np.array([b, g, rng.uniform(.90, 1.15) * b]); e = rng.normal(0, .01)
    gB.append(proj([1/3]*3, c) + e - 0.49); gC.append(proj([0,.5,.5], c) + e - 0.49)
print(f"P(gain>=0.03): B={np.mean(np.array(gB)>=.03):.2f} C={np.mean(np.array(gC)>=.03):.2f}  mean gain B={np.mean(gB):+.3f} C={np.mean(gC):+.3f}")
