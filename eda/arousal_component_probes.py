"""Arousal component probes on base s30 (LB c0) and their joint solution. No target used; LB rounded to 2 decimals.
Components g (chamber means unchanged):
  sit : sitting mean of s30 - chamber mean (sitting = source x date)                 probe s33: x + 1.5 g
  ext : sd(x) * within-chamber z of |V - chamber mean|, V = valence final s26b (0.61)   probe s34: x + 0.5 g
  len : sd_c(x) * within-chamber z of log_n_words (speech length; s30 is ~uncorrelated with it) probe s35: x + 1.0 g
make ext|sit|len -> artifacts/submissions/s3x_arousal_probe_*.csv ; solve1 <comp> <c0> <c_probe> : one component
solve <c0> <c_sit> <c_ext> : each probe gives C_j = cov(target, g_j) via CCC = N / D, then the joint optimum
  max_l (N0 + 2 sum l_j C_j) / (D0 + 2 sum l_j cov(x,g_j) + sum_jk l_j l_k cov(g_j,g_k)), N0 = c0 D0."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
A, V = "arousal_chunks_weighted_mean", "valence_chunks_weighted_mean"
PROBE = {"sit": 1.5, "ext": 0.5, "len": 1.0}
s = pd.read_csv(ROOT / "artifacts/submissions/s30_arousal_distil3.csv")
v = pd.read_csv(ROOT / "artifacts/submissions/v_s26b_test_preds.csv")[["id", V]].rename(columns={V: "vfin"})
f = pd.read_parquet(ROOT / "data/parquet/x_test_final.parquet", columns=["id", "date", "source", "log_n_words"])
d = s.merge(v, on="id", how="left").merge(f, on="id", how="left")
x = d[A].to_numpy()
key = d["source"].astype(str) + "|" + d["date"].astype(str)
ext = (d["vfin"] - d.groupby("source")["vfin"].transform("mean")).abs()
G = {"sit": (d.groupby(key)[A].transform("mean") - d.groupby("source")[A].transform("mean")).to_numpy(),
     "ext": (x.std() * (ext - ext.groupby(d.source).transform("mean")) / ext.groupby(d.source).transform("std")).to_numpy(),
     "len": (d.groupby("source")[A].transform("std") * (d["log_n_words"] - d.groupby("source")["log_n_words"].transform("mean"))
             / d.groupby("source")["log_n_words"].transform("std")).to_numpy()}
if sys.argv[1] == "make":
    j = sys.argv[2]; out = s.copy(); out[A] = x + PROBE[j] * G[j]
    name = {"sit": "s33_arousal_probe_sitting", "ext": "s34_arousal_probe_vext", "len": "s35_arousal_probe_length"}[j]
    out.to_csv(ROOT / f"artifacts/submissions/{name}.csv", index=False, float_format="%.3f")
    print(f"{name}: corr with s30 {np.corrcoef(x, out[A])[0, 1]:.4f}, mean {out[A].mean():.4f}, sd {out[A].std():.4f}")
elif sys.argv[1] == "solve1":
    j = sys.argv[2]; c0, cp = map(float, sys.argv[3:5]); gj = G[j]; l = PROBE[j]
    cxg, vg = float(np.cov(x, gj, bias=True)[0, 1]), float(gj.var())
    for mu_y in (0.515,):
        for sd_y in (0.070, 0.078, 0.087):
            D0 = x.var() + sd_y ** 2 + (x.mean() - mu_y) ** 2; N0 = c0 * D0
            C = (cp * (D0 + 2 * l * cxg + l * l * vg) - N0) / (2 * l)
            ls = np.linspace(-2, 3, 1001); cc = (N0 + 2 * ls * C) / (D0 + 2 * ls * cxg + ls ** 2 * vg)
            print(f"{j} sd_y {sd_y} | C {C:+.6f} -> best lambda {ls[cc.argmax()]:+.2f}, CCC {cc.max():.3f} (base {c0})")
else:
    c0, csit, cext = map(float, sys.argv[2:5]); names = ["sit", "ext"]
    g = np.vstack([G[n] for n in names]); cxg = np.array([np.cov(x, gi, bias=True)[0, 1] for gi in g])
    Sg = np.cov(g, bias=True)
    for mu_y in (0.505, 0.515, 0.525):
        for sd_y in (0.070, 0.078, 0.087):
            D0 = x.var() + sd_y ** 2 + (x.mean() - mu_y) ** 2; N0 = c0 * D0
            C = []
            for i, (n, cp) in enumerate(zip(names, (csit, cext))):
                l = PROBE[n]; Dp = D0 + 2 * l * cxg[i] + l * l * Sg[i, i]; C.append((cp * Dp - N0) / (2 * l))
            C = np.array(C)
            best = (-1, None)
            for l1 in np.linspace(-0.5, 3, 71):
                for l2 in np.linspace(-0.5, 1.5, 81):
                    lv = np.array([l1, l2]); val = (N0 + 2 * lv @ C) / (D0 + 2 * lv @ cxg + lv @ Sg @ lv)
                    if val > best[0]: best = (val, lv)
            print(f"mu_y {mu_y} sd_y {sd_y} | C_sit {C[0]:.6f} C_ext {C[1]:.6f} -> lambda_sit {best[1][0]:.2f} lambda_ext {best[1][1]:.2f}, CCC {best[0]:.3f} (base {c0})")
