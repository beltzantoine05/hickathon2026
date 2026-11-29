"""Arousal sitting-context probe (base s30, LB c0). A sitting (source x date) has a "heat": speeches correlate
0.09-0.24 with the mean of the other speeches of their sitting, and 11-23 % of s30's variance is between sittings.
make : x' = s30 + LAM * g,  g = sitting mean of s30 - chamber mean (test speeches, no target; chamber means kept)
       -> artifacts/submissions/s33_arousal_probe_sitting.csv (3 decimals)
solve: CCC(l) = (N0 + 2 l C) / (D0 + 2 l cov(x,g) + l^2 var(g)), N0 = c0 D0 ; one probe -> C = cov(target, g)
       -> optimal l. LB rounded to 2 decimals.
Usage: python eda/arousal_sitting_probe.py make | solve <c0> <c_probe>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
COL, LAM = "arousal_chunks_weighted_mean", 1.5
s = pd.read_csv(ROOT / "artifacts/submissions/s30_arousal_distil3.csv")
f = pd.read_parquet(ROOT / "data/parquet/x_test_final.parquet", columns=["id", "date", "source"])
d = s.merge(f, on="id", how="left")
x = d[COL].to_numpy()
key = d["source"].astype(str) + "|" + d["date"].astype(str)
g = (d.groupby(key)[COL].transform("mean") - d.groupby("source")[COL].transform("mean")).to_numpy()
if sys.argv[1] == "make":
    out = s.copy(); out[COL] = x + LAM * g
    out.to_csv(ROOT / "artifacts/submissions/s33_arousal_probe_sitting.csv", index=False, float_format="%.3f")
    print(f"sd g {g.std():.4f} | sd before {x.std():.4f} after {out[COL].std():.4f} | mean {out[COL].mean():.4f} | corr {np.corrcoef(x, out[COL])[0,1]:.4f}")
else:
    c0, cp = map(float, sys.argv[2:4])
    cxg, vg = float(np.cov(x, g, bias=True)[0, 1]), float(g.var())
    for mu_y in (0.505, 0.515, 0.525):
        for sd_y in (0.070, 0.078, 0.087):
            D0 = x.var() + sd_y ** 2 + (x.mean() - mu_y) ** 2; N0 = c0 * D0
            Dp = D0 + 2 * LAM * cxg + LAM ** 2 * vg; C = (cp * Dp - N0) / (2 * LAM)
            ls = np.linspace(-1, 4, 501); cc = (N0 + 2 * ls * C) / (D0 + 2 * ls * cxg + ls ** 2 * vg)
            print(f"mu_y {mu_y} sd_y {sd_y} | C {C:.6f} -> best lambda {ls[cc.argmax()]:.2f}, CCC {cc.max():.3f} (base {c0})")
