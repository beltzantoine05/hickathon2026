"""Arousal levers 3 (chunk structure / length) and 4 (time trend), label-free.
Implied covariances from the 8 arousal uploads -> CCC prediction at scale (0.50, 0.055) for one-change candidates,
split into identifiable part (projection on span of uploads) and unidentifiable residual (bounded).
Run: .venv/bin/python eda/arousal_length_time.py"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hk import config as C
from hk.data import _prepared
from hk.unsup import RECIPES, rescale
from hk import arousal_composite as AC, arousal_dom as AD

df = _prepared(C.TEST_FILE); R = RECIPES["arousal"]; src = df["source"].astype(str).values
def fill(x): x = np.asarray(x, float); return np.where(np.isfinite(x), x, np.nanmean(x))
raw = {"nrc": R["nrc_raw"](df), "lexg": R["lex_glove"](df), "eb": R["eb_mom"](df), "comp": R["composite"](df),
       "delex": R["composite_delex"](df), "hot": R["delex_hot"](df), "vint": R["delex_vint"](df)}
st = AD.load(); z6 = AC._z(AD._z6_raw(df, st), *st["z6"]); raw["compdom"] = (5 * fill(raw["comp"]) + z6) / 6
def sub(x, m=None, s=None):
    x = fill(x); return np.round(rescale(x, m, s, float(np.mean(x)), float(np.std(x))), 3)
U = {"s01": (sub(raw["nrc"]), .13), "s02": (sub(raw["lexg"], .50, .02), .12), "s03": (sub(raw["eb"], .545, .027), .09),
     "s05": (sub(raw["comp"], .5, .055), .40), "s08": (sub(raw["compdom"], .5, .055), .35),
     "s09": (sub(raw["delex"], .5, .055), .43), "s10": (sub(raw["hot"], .5, .055), .44), "s12": (sub(raw["vint"], .5, .055), .42)}
names = list(U); P = np.stack([U[k][0] for k in names]); lb = np.array([U[k][1] for k in names])
mu, sd = P.mean(1), P.std(1); Pc = P - mu[:, None]
Cm = np.corrcoef(P); ev = np.linalg.eigvalsh(Cm); print("upload corr eigenvalues:", ev.round(4))
sp = lambda a, b: pd.Series(a).corr(pd.Series(b), method="spearman")
def zin(x, by=src):
    x = pd.Series(np.asarray(x, float)); g = x.groupby(by)
    return ((x - g.transform("mean")) / g.transform("std")).fillna(0).to_numpy()
z09 = fill(raw["delex"]); z09 = (z09 - z09.mean()) / z09.std()
nw = np.expm1(df["log_n_words"].to_numpy(float)); nt = np.expm1(df["log_n_tokens"].to_numpy(float))
print(f"n_words median {np.median(nw):.0f} p90 {np.percentile(nw,90):.0f}; n_tokens median {np.median(nt):.0f} p90 {np.percentile(nt,90):.0f}")
# ---- lever 3a: dispersion of s09 by length
bins = pd.cut(nw, [0, 10, 20, 37, 70, 128, 256, 1e4])
t = pd.DataFrame({"z09": z09, "zin09": zin(z09), "nrc": fill(raw["nrc"]), "b": bins}).groupby("b").agg(
    n=("z09", "size"), sd_s09=("z09", "std"), sd_s09_win=("zin09", "std"), sd_nrc=("nrc", "std"), mean_s09=("z09", "mean"))
print("s09 dispersion by n_words bin (sd of global z / within-chamber z; raw lexicon sd):\n", t.round(3).to_string())
for cs in [64, 128, 256]:
    k = np.ceil(np.maximum(nt, 1) / cs); print(f"chunk {cs}: share n_chunks>1 = {np.mean(k>1):.3f}, >2 = {np.mean(k>2):.3f}")
# ---- lever 4: year trend of s09 within chamber
yr = df["year"].to_numpy(float)
print("corr(s09, year) within chamber:", {s: round(np.corrcoef(z09[src == s], yr[src == s])[0, 1], 3) for s in np.unique(src)})
ym = pd.DataFrame({"z": z09, "s": src, "y": yr}).pivot_table(index="y", columns="s", values="z", aggfunc="mean")
print("s09 yearly mean (every 3rd year):\n", ym.iloc[::3].round(2).to_string())
zl = zin(df["log_n_words"].to_numpy(float)); zy = zin(yr)
print("corr of z(len|chamber), z(year|chamber) with uploads:")
print(pd.DataFrame({"zlen": [np.corrcoef(zl, p)[0, 1] for p in P], "zyear": [np.corrcoef(zy, p)[0, 1] for p in P]}, index=names).round(3).T.to_string())
# ---- candidates (standardised score; mapped to 0.50/0.055)
k128 = np.ceil(np.maximum(nt, 1) / 128)
cands = {"A_hetero_c128": (z09 - 0) / np.sqrt(k128), "B_len+": z09 + .3 * zl, "C_len-": z09 - .3 * zl, "D_year+": z09 + .3 * zy}
cands = {k: (v - v.mean()) / v.std() * .055 + .5 for k, v in cands.items()}
cands["s09"] = (z09 * .055 + .5)
# regression of each candidate on the span (truncated SVD for stability)
def proj(x, tol):
    U_, S_, Vt = np.linalg.svd(Pc.T, full_matrices=False); keep = S_ > tol * S_[0]
    beta = Vt[keep].T @ ((U_[:, keep].T @ (x - x.mean())) / S_[keep]); e = (x - x.mean()) - Pc.T @ beta
    return beta, e
def ccc(cov, m, s, ps=.055, pm=.5): return 2 * cov / (s**2 + ps**2 + (m - pm)**2)
def covs(m, s, l): return l * (s**2 + sd**2 + (m - mu)**2) / 2
rng = np.random.default_rng(0); grid = []
Ci = np.linalg.pinv(Cm, rcond=1e-4)
for m in np.arange(.42, .62, .005):
    for s in np.arange(.02, .20, .0025):
        ok = 0
        for _ in range(30):
            r = covs(m, s, lb + rng.uniform(-.005, .005, 8)) / (s * sd)
            if np.all(np.abs(r) <= 1) and r @ Ci @ r <= 1: ok += 1
        if ok: grid.append((m, s, ok / 30))
G = np.array(grid); w = G[:, 2] / G[:, 2].sum()
print(f"feasible (m,s): {len(G)} pts, m {G[:,0].min():.3f}-{G[:,0].max():.3f}, s {G[:,1].min():.4f}-{G[:,1].max():.4f}; wmean m={w@G[:,0]:.3f} s={w@G[:,1]:.4f}")
print("cand | sp(s09) | resid sd/total | CCC identifiable median [p10,p90] (LB noise +-.005, tol 1e-2/1e-3) | gain vs s09 P>0 | dCCC per +0.1 rho(resid)")
for tol in [1e-2, 1e-3]:
    for k, x in cands.items():
        beta, e = proj(x, tol); b9, _e9 = proj(cands["s09"], tol); v, g = [], []
        for (m, s, _) in G:
            for _ in range(10):
                l = lb + rng.uniform(-.005, .005, 8); c = covs(m, s, l)
                v.append(ccc(beta @ c, m, s)); g.append(ccc(beta @ c, m, s) - ccc(b9 @ c, m, s))
        v, g = np.array(v), np.array(g); sm = w @ G[:, 1]
        dper = ccc(.1 * sm * e.std(), w @ G[:, 0], sm)
        print(f"tol{tol:g} {k:14s} {sp(x, cands['s09']):.3f} | {e.std()/x.std():.3f} | {np.median(v):.3f} [{np.percentile(v,10):.3f},{np.percentile(v,90):.3f}] | {np.mean(g>0):.2f} (med {np.median(g):+.3f}) | {dper:+.4f}")
