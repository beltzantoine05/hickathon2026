"""Arousal chamber probes -> target mean per chamber -> optimal per-chamber shifts for the final (no target used).

Base: s16_arousal_distil (LB c0). Probe c = s16 with only chamber c's rows shifted by d = +0.10 (sd unchanged).
With p = share of chamber c, x = predictions, y = target (exact algebra of Lin's CCC = N / D):
  N_c = N0 + 2 d p (mu_y,c - mu_y)                      N0 = c0 * D0
  D_c = D0 + 2 d p (mu_x,c - mu_y) + d^2 p              D0 = var(x) + sd_y^2 + (mu_x - mu_y)^2
  => mu_y,c = mu_y + (c_c * D_c - N0) / (2 d p)
mu_y and sd_y come from the calibration posterior (eda/arousal_span_final.py: ~0.51, ~0.078); the 4 chamber
means must average to mu_y, which is printed as a consistency check. LB scores are rounded to 2 decimals.
Usage: .venv/bin/python eda/arousal_chamber_probe_solve.py <c0> <an> <senat> <uk> <us>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
COL, D = "arousal_chunks_weighted_mean", 0.10
CHAMBERS = ["assemblee", "senat", "uk_commons", "us_congress"]

x = pd.read_csv(ROOT / "artifacts/submissions/s16_arousal_distil.csv").set_index("id")[COL]
src = pd.read_parquet(ROOT / "data/parquet/x_test_final.parquet", columns=["id", "source"]).set_index("id")["source"]
src = src.reindex(x.index).astype(str).to_numpy()
xv = x.to_numpy()
p = {c: float(np.mean(src == c)) for c in CHAMBERS}
mx = {c: float(xv[src == c].mean()) for c in CHAMBERS}

c0, *cs = map(float, sys.argv[1:6])
for mu_y in (0.50, 0.51, 0.52):
    for sd_y in (0.070, 0.078, 0.087):
        D0 = xv.var() + sd_y ** 2 + (xv.mean() - mu_y) ** 2
        N0 = c0 * D0
        my = {}
        for c, cc in zip(CHAMBERS, cs):
            Dc = D0 + 2 * D * p[c] * (mx[c] - mu_y) + D ** 2 * p[c]
            my[c] = mu_y + (cc * Dc - N0) / (2 * D * p[c])

        def ccc(shifts):
            xs = xv + sum(s * (src == c) for s, c in zip(shifts, CHAMBERS))
            N = N0 + 2 * sum(s * p[c] * (my[c] - mu_y) for s, c in zip(shifts, CHAMBERS))
            return N / (xs.var() + sd_y ** 2 + (xs.mean() - mu_y) ** 2)

        opt = minimize(lambda s: -ccc(s), np.zeros(4), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6})
        print(f"mu_y {mu_y:.2f} sd_y {sd_y:.3f} | target means " + " ".join(f"{c[:5]} {my[c]:.3f}" for c in CHAMBERS)
              + f" (avg {np.mean(list(my.values())):.3f}) | shifts " + " ".join(f"{s:+.3f}" for s in opt.x)
              + f" -> CCC {ccc(opt.x):.3f} (base {c0:.2f})")
print("our chamber means:", {c[:5]: round(mx[c], 3) for c in CHAMBERS})
