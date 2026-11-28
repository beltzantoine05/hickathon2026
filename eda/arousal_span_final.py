"""Arousal: implied correlations with all 10 LB scores at the now-known calibration (mu_y 0.50-0.52, sd_y 0.070-0.087).
Basis vectors cached by eda/arousal_push050.py. Projects round-weight ranking changes at the (0.50, 0.075) scale.
Run: .venv/bin/python eda/arousal_span_final.py"""
import sys; from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
NB = ["nrc", "lexg", "eb", "comp", "dom", "hot", "vint"]
Bd = pd.read_parquet(ROOT / "artifacts/cache/arousal_basis.parquet")
U = pd.read_parquet(ROOT / "artifacts/cache/arousal_uploads.parquet")
d = Bd["delex"].to_numpy(); h = Bd["hot"].to_numpy()
s14 = d + 0.3 * h; U["s14"] = np.round(0.48 + 0.075 * (s14 - s14.mean()) / s14.std(), 3)
UP = ["s01", "s02", "s03", "s05", "s08", "s09", "s10", "s12", "s13", "s14"]
LB = np.array([.13, .12, .09, .40, .35, .43, .44, .42, .46, .44])
B = Bd[NB].to_numpy(); B = (B - B.mean(0)) / B.std(0); C = np.corrcoef(B.T); Ci = np.linalg.inv(C)
P = U[UP].to_numpy(); mp, sp = P.mean(0), P.std(0); Uz = (P - mp) / sp
A, *_ = np.linalg.lstsq(B, Uz, rcond=None); print("upload R2 on basis:", (1 - ((Uz - B @ A) ** 2).mean(0)).round(3))
Dz = (d - d.mean()) / d.std(); wd, *_ = np.linalg.lstsq(B, Dz, rcond=None)
print("corr with delex:", dict(zip(NB, (C @ wd).round(2))))
rng = np.random.default_rng(0); RB = []
for _ in range(60000):
    m, s = rng.uniform(.50, .52), rng.uniform(.070, .087)
    lb = LB + rng.uniform(-.005, .005, len(LB)) + rng.normal(0, .005, len(LB))
    rU = lb * (sp**2 + s**2 + (mp - m)**2) / (2 * sp * s)
    rb, *_ = np.linalg.lstsq(A.T, rU, rcond=None)
    if np.max(np.abs(A.T @ rb - rU)) < .015 and rb @ Ci @ rb <= 1: RB.append((m, s, *rb))
RB = np.array(RB); print(f"accepted {len(RB)}; basis implied rho median [p10,p90]:")
for i, k in enumerate(NB): print(f"  {k:5s} {np.median(RB[:,2+i]):+.3f} [{np.percentile(RB[:,2+i],10):+.3f},{np.percentile(RB[:,2+i],90):+.3f}]")
def ccc(rho, m, s, pm=.50, ps=.075): return 2 * rho * s * ps / (s**2 + ps**2 + (m - pm)**2)
e = {k: np.eye(len(NB))[i] for i, k in enumerate(NB)}
cand = {"s13 delex": wd, "delex+.3hot (s10@.50)": wd + .3 * e["hot"] * 1,
        "delex-.3dom": wd - .3 * e["dom"], "delex+.3hot-.3dom": wd + .3 * e["hot"] - .3 * e["dom"],
        "delex-.3vint": wd - .3 * e["vint"], "delex+.3lexg": wd + .3 * e["lexg"], "delex-.3lexg": wd - .3 * e["lexg"],
        "delex-.2nrc-.2eb": wd - .2 * e["nrc"] - .2 * e["eb"]}
base = None; res = {}
for k, w in cand.items():
    r = RB[:, 2:] @ w / np.sqrt(w @ C @ w); c = ccc(r, RB[:, 0], RB[:, 1]); res[k] = c
for k, c in res.items():
    g = c - res["s13 delex"]
    print(f"{k:24s} {np.median(c):.3f} [{np.percentile(c,10):.3f},{np.percentile(c,90):.3f}] P(g>=.03) {np.mean(g>=.03):.2f}")
W = (Ci @ RB[:, 2:].T).T; ropt = np.sqrt(np.einsum('ij,jk,ik->i', W, C, W))
print("span ceiling (OLS weights) CCC median:", np.median(ccc(ropt, RB[:, 0], RB[:, 1])).round(3),
      "| median weights (comp=1):", dict(zip(NB, np.median(W / W[:, [3]], 0).round(2))))
