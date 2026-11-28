"""Arousal: between-chamber vs within-chamber decomposition of the 9 LB-scored uploads (no target, no probe).
y = mu_c + e (e within-chamber, sd sigma_w). For upload k: cov(p,y) = sum_c pi_c (m_kc-m_k)(mu_c-mu) + cov_w(q_k,e).
Given (mu, sigma_w, offsets d_c), each LB score implies a within-chamber correlation r_k; feasibility = joint PSD
(r' W^-1 r <= 1, W = pooled within-chamber corr of uploads) + s09/s13 agreement. Then project s13 + offsets.
Run: PYTHONPATH=. .venv/bin/python eda/arousal_chamber_offsets.py   (first run builds artifacts/cache/arousal_uploads.parquet)"""
import numpy as np, pandas as pd
from pathlib import Path
from hk import config as C

CACHE = C.ART_DIR / "cache" / "arousal_uploads.parquet"
LB = {"s01": .13, "s02": .12, "s03": .09, "s05": .40, "s08": .35, "s09": .43, "s10": .44, "s12": .42, "s13": .46}
FILES = {"s05": "s05_arousal", "s08": "s08_arousal_dom", "s09": "s09_arousal_delex", "s10": "s10_arousal_hot",
         "s12": "s12_arousal_vint", "s13": "s13_arousal_sd075"}
SRC = ["assemblee", "senat", "uk_commons", "us_congress"]


def build():
    from hk.data import _prepared
    from hk.unsup import RECIPES, rescale
    df = _prepared(C.TEST_FILE); R = RECIPES["arousal"]
    def sub(x, m=None, s=None):
        x = np.where(np.isnan(x), np.nanmean(x), x)
        return np.round(rescale(x, m, s, float(np.mean(x)), float(np.std(x))), 3)
    out = pd.DataFrame({"id": df["id"].to_numpy(), "source": df["source"].astype(str).to_numpy()})
    out["s01"] = sub(R["nrc_raw"](df)); out["s02"] = sub(R["lex_glove"](df), .50, .02); out["s03"] = sub(R["eb_mom"](df), .545, .027)
    for k, f in FILES.items():
        d = pd.read_csv(C.ART_DIR / "submissions" / f"{f}.csv", usecols=["id", "arousal_chunks_weighted_mean"])
        out[k] = out["id"].map(d.set_index("id")["arousal_chunks_weighted_mean"]).to_numpy()
    out.to_parquet(CACHE); return out


df = pd.read_parquet(CACHE) if CACHE.exists() else build()
K = list(LB); lb = np.array([LB[k] for k in K]); P = df[K].to_numpy(float); src = df["source"].to_numpy()
pi = np.array([(src == s).mean() for s in SRC]); G = np.stack([(src == s) for s in SRC], 1)
M = np.stack([P[src == s].mean(0) for s in SRC])            # chamber means (4 x K)
mbar = P.mean(0); sdt = P.std(0)
Q = P - M[np.searchsorted(SRC, src) if False else [SRC.index(s) for s in src]]  # within residuals
sdw = Q.std(0); W = np.corrcoef(Q.T)
print("pi:", dict(zip(SRC, pi.round(3))))
print(pd.DataFrame(np.vstack([M, sdt, sdw, np.sqrt(np.maximum(sdt**2 - sdw**2, 0))]), SRC + ["sd_tot", "sd_within", "sd_between"], K).round(4).to_string())
# drop s13 (same ranking as s09) from W for PSD check; keep it as agreement constraint
idx = [i for i, k in enumerate(K) if k != "s13"]; Wi = np.linalg.pinv(W[np.ix_(idx, idx)])
i09, i13 = K.index("s09"), K.index("s13")
print("within corr s09/s13: %.4f" % W[i09, i13])

rng = np.random.default_rng(0); N = 400_000
mu = rng.uniform(.40, .60, N); sw = rng.uniform(.02, .20, N)
# offsets: free 3 dof, sd of each in [-0.10, 0.10], centred with pi weights
D = rng.uniform(-.10, .10, (N, 4)); D -= (D @ pi)[:, None]
def solve(mu, sw, D, lbv):
    sB2 = (D**2) @ pi; sy2 = sw**2 + sB2
    bcov = D @ (pi[:, None] * (M - mbar))                     # N x K between cov
    den = sdt**2 + sy2[:, None] + (mbar - mu[:, None])**2
    wcov = lbv * den / 2 - bcov
    return wcov / (sdw * sw[:, None])                          # within corr r_k
acc = np.zeros(N); NR = 12; R2 = np.zeros(N)
for _ in range(NR):
    r = solve(mu, sw, D, lb + rng.uniform(-.005, .005, len(K)))
    rr = r[:, idx]; q = np.einsum("ni,ij,nj->n", rr, Wi, rr)
    ok = (np.abs(r).max(1) <= 1) & (q <= 1) & (np.abs(r[:, i09] - r[:, i13]) <= .012)
    acc += ok; R2 += np.where(ok, q, 0)
w = acc / NR; F = w > 0
print(f"\nfeasible: {F.mean():.4f} of prior samples")
fr, en = D[:, :2] @ pi[:2] / pi[:2].sum(), D[:, 2:] @ pi[2:] / pi[2:].sum()
gap = fr - en; sB = np.sqrt((D**2) @ pi); ratio = sB / sw
def q_(x, ww=w): o = np.argsort(x); c = np.cumsum(ww[o]) / ww.sum(); return [x[o][np.searchsorted(c, p)] for p in (.1, .5, .9)]
print("posterior (uniform prior x feasibility):")
print("  mu %.3f [%.3f, %.3f]" % tuple([q_(mu)[1]] + q_(mu)[::2]))
print("  sigma_w %.3f [%.3f, %.3f]" % tuple([q_(sw)[1]] + q_(sw)[::2]))
print("  FR-EN gap %.3f [%.3f, %.3f]   P(gap>0)=%.2f" % (q_(gap)[1], q_(gap)[0], q_(gap)[2], (w * (gap > 0)).sum() / w.sum()))
for j, s in enumerate(SRC): print(f"  d_{s:11s} {q_(D[:, j])[1]:+.3f} [{q_(D[:, j])[0]:+.3f}, {q_(D[:, j])[2]:+.3f}]")
print("  sd_between/sigma_w %.2f [%.2f, %.2f]" % (q_(ratio)[1], q_(ratio)[0], q_(ratio)[2]))
print("  prior gap sd %.3f vs posterior sd %.3f (shrink = identifiability)" % (gap.std(), np.sqrt((w * (gap - (w @ gap) / w.sum())**2).sum() / w.sum())))
# also with plausible-R2 restriction (within R2 of best combo <= 0.6)
R2m = np.where(acc > 0, R2 / np.maximum(acc, 1), 9); w2 = w * (R2m <= .6)
print("  [R2<=0.6] FR-EN gap %.3f [%.3f, %.3f] P(gap>0)=%.2f  feasible %.4f" % (*q_(gap, w2)[1:2], q_(gap, w2)[0], q_(gap, w2)[2], (w2 * (gap > 0)).sum() / w2.sum(), (w2 > 0).mean()))

# projection: s13 + offsets d_hat (FR vs EN only, amplitude a) at mean 0.50; within part unchanged (sd 0.075 total approx)
k13 = i13
def ccc_new(mu, sw, D, r13, dvec):
    sB2 = (D**2) @ pi; sy2 = sw**2 + sB2
    m_new = M[:, k13] - mbar[k13] + .50 + dvec - dvec @ pi        # chamber means of new pred
    var_new = sdw[k13]**2 + ((m_new - m_new @ pi)**2) @ pi
    cov = r13 * sdw[k13] * sw + D @ (pi * (m_new - m_new @ pi))
    return 2 * cov / (var_new + sy2 + (.50 - mu)**2)
sel = np.where(F)[0]; sel = rng.choice(sel, min(len(sel), 40000), p=w[sel] / w[sel].sum())
r = solve(mu[sel], sw[sel], D[sel], lb); r13 = r[:, k13]
base = ccc_new(mu[sel], sw[sel], D[sel], r13, np.zeros(4))
print("\nbaseline s13 recomputed: median %.3f" % np.median(base))
for a in [-.03, -.02, -.01, .01, .02, .03]:
    dv = np.array([a, a, 0, 0]) - a * pi[:2].sum()             # FR +a vs EN
    g = ccc_new(mu[sel], sw[sel], D[sel], r13, dv) - base
    print(f"  FR{a:+.2f} vs EN: gain median {np.median(g):+.4f} [p10 {np.percentile(g,10):+.4f}, p90 {np.percentile(g,90):+.4f}]  P(g>=.03)={np.mean(g>=.03):.2f} P(g<=-.03)={np.mean(g<=-.03):.2f}")
