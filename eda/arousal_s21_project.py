"""Project LB CCC of s21 (no-train) and s15/s16 with the implied-corr posterior of arousal_span_final.py."""
import sys, io, contextlib; from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.argv = ["x"]; buf = io.StringIO()
with contextlib.redirect_stdout(buf): exec(open(ROOT / "eda/arousal_span_final.py").read())
for s in ["s13_arousal_sd075", "s15_arousal_hotneg", "s16_arousal_distil", "s21_arousal_notrain"]:
    x = pd.read_csv(ROOT / f"artifacts/submissions/{s}.csv")["arousal_chunks_weighted_mean"].to_numpy()
    xz = (x - x.mean()) / x.std(); w, *_ = np.linalg.lstsq(B, xz, rcond=None); r2 = 1 - ((xz - B @ w) ** 2).mean()
    r = RB[:, 2:] @ w / np.sqrt(w @ C @ w) * np.sqrt(r2)  # residual assumed uncorrelated with target (lower bound)
    c = ccc(r, RB[:, 0], RB[:, 1], x.mean(), x.std())
    print(f"{s:22s} m={x.mean():.3f} sd={x.std():.3f} R2={r2:.3f} rho {np.median(r):.3f} CCC {np.median(c):.3f} [{np.percentile(c,10):.3f},{np.percentile(c,90):.3f}]")
print("posterior mu_y", np.median(RB[:,0]).round(3), "sd_y", np.median(RB[:,1]).round(3), "n", len(RB))
