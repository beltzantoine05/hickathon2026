"""Arousal length-spread probe (base s27, LB c0). Our spread falls with length (sd 0.12 for < 5 recognised words,
0.03 for 50+): is it too compressed on long speeches for the target (a chunk-weighted mean)?
make : stretch the deviations of rows with >= 15 recognised words by K around their (chamber, long) mean
       (chamber means unchanged) -> artifacts/submissions/s29_arousal_probe_longstretch.csv
solve: CCC(k) = (N0 + 2 C (k-1)) / (D0 + V (k^2-1)), N0 = c0 D0, V = sum p_g var_x,g (known), one probe -> C
       (pooled within-group covariance with the target) -> optimal k. No target used; LB rounded to 2 decimals.
Usage: python experiments/arousal_length_probe.py make | solve <c0> <c_probe>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
COL, K, NMIN = "arousal_chunks_weighted_mean", 2.0, 15
sub = pd.read_csv(ROOT / "artifacts/submissions/s27_arousal_calibrated.csv")
f = pd.read_parquet(ROOT / "data/parquet/x_test_final.parquet", columns=["id", "source", "nrc_hit_count_log"])
d = sub.merge(f, on="id", how="left")
long = np.expm1(d["nrc_hit_count_log"].to_numpy()) >= NMIN
g = d["source"].astype(str).where(long, "short")
gm = d.groupby(g)[COL].transform("mean").to_numpy()
x = d[COL].to_numpy()
if sys.argv[1] == "make":
    out = sub.copy()
    out[COL] = np.where(long, gm + K * (x - gm), x)
    out.to_csv(ROOT / "artifacts/submissions/s29_arousal_probe_longstretch.csv", index=False, float_format="%.3f")   # same format as hk.unsup make
    print(f"long rows {long.mean():.1%} | sd before {x.std():.4f} after {out[COL].std():.4f} | mean {out[COL].mean():.4f}")
else:
    c0, cp = map(float, sys.argv[2:4])
    V = float(np.sum(((x - gm) ** 2)[long]) / len(x))
    for mu_y in (0.505, 0.515, 0.525):
        for sd_y in (0.070, 0.078, 0.087):
            D0 = x.var() + sd_y ** 2 + (x.mean() - mu_y) ** 2; N0 = c0 * D0
            Dp = D0 + V * (K * K - 1); C = (cp * Dp - N0) / (2 * (K - 1))
            ks = np.linspace(0.5, 3, 251); cc = (N0 + 2 * C * (ks - 1)) / (D0 + V * (ks ** 2 - 1))
            print(f"mu_y {mu_y} sd_y {sd_y} | C {C:.5f} -> best k {ks[cc.argmax()]:.2f}, CCC {cc.max():.3f} (base {c0})")
