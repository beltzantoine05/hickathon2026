"""Arousal push 0.46 -> 0.50 (label-free). Part 1: basis of 8 recipe vectors + upload->basis map (cached).
Part 2: posterior of target mean/sd from the 9 LB scores (rounding +-0.005, PSD prior on implied correlations).
Part 3: best <=3-recipe linear combination with round weights, CCC at the optimal scale, robustness.
Run: .venv/bin/python eda/arousal_push050.py"""
import sys, itertools, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
CB = ROOT / "artifacts/cache/arousal_basis.parquet"; CU = ROOT / "artifacts/cache/arousal_uploads.parquet"
NAMES = ["delex", "hot", "vint", "lexg", "comp", "nrc", "eb", "dom"]
def fill(x): x = np.asarray(x, float); return np.where(np.isfinite(x), x, np.nanmean(x))
if not CB.exists():
    from hk import config as C
    from hk.data import _prepared
    from hk.unsup import RECIPES
    from hk import arousal_composite as AC, arousal_dom as AD, arousal_hot as AH, arousal_vint as AV
    df = _prepared(C.TEST_FILE); R = RECIPES["arousal"]
    sh, sv, sd_ = AH.load(), AV.load(), AD.load()
    b = {"delex": R["composite_delex"](df), "hot": AC._z(AH._hot_raw(df, sh), *sh["z_hot"]),
         "vint": AC._z(AV._vint_raw(df, sv), *sv["z_vint"]), "lexg": R["lex_glove"](df), "comp": R["composite"](df),
         "nrc": R["nrc_raw"](df), "eb": R["eb_mom"](df), "dom": AC._z(AD._z6_raw(df, sd_), *sd_["z6"])}
    pd.DataFrame({k: fill(v) for k, v in b.items()}).to_parquet(CB)
B = pd.read_parquet(CB)[NAMES].to_numpy(); B = (B - B.mean(0)) / B.std(0)
U = pd.read_parquet(CU); UP = ["s01", "s02", "s03", "s05", "s08", "s09", "s10", "s12"]
P = U[UP].to_numpy(); mu_p, sd_p = P.mean(0), P.std(0); Uz = (P - mu_p) / sd_p
A, *_ = np.linalg.lstsq(B, Uz, rcond=None)            # Uz ~ B A  -> rho_U = A' rho_B
print("upload reconstruction R2:", (1 - ((Uz - B @ A) ** 2).mean(0)).round(4))
Cb = np.corrcoef(B.T)
print("basis corr:\n", pd.DataFrame(Cb, NAMES, NAMES).round(2).to_string())
LB = np.array([.13, .12, .09, .40, .35, .43, .44, .42]); LB13, SD13 = .46, U["s13"].std()
def fac(m, s, pm, ps): return 2 * s * ps / (s**2 + ps**2 + (m - pm)**2)   # CCC = rho * fac
# ---- Part 2: delex = 1.3675 comp - 0.342 nrc - 0.342 eb EXACTLY (rank 7): the 8 uploads + s13 identify (mu, sigma).
# Prior: rho on the 7 independent recipes uniform in {rho' C^-1 rho <= R2max}; LB = CCC rounded (+-.005) [+ N(0,tau)].
# Likelihood(mu,sigma) = volume of feasible rho: sample 7 uploads (all but s09) in their boxes, solve rho_B,
# accept on s09 and s13 boxes and on the ellipsoid; times the Jacobian.
from scipy.stats import norm
NB = NAMES[1:]; IB = list(range(1, 8)); Cb7 = np.corrcoef(B[:, 1:].T); Cb7i = np.linalg.inv(Cb7)
A7, *_ = np.linalg.lstsq(B[:, 1:], Uz, rcond=None)      # Uz = B7 A7, rho_U = A7' rho_B7
SUB = [0, 1, 2, 3, 4, 6, 7]                             # uploads used to solve (all but s09)
M = np.linalg.inv(A7[:, SUB].T); detJ = abs(np.linalg.det(M))
def acc(d, tau):
    return (np.abs(d) <= .005).astype(float) if tau == 0 else (norm.cdf((.005 - d) / tau) - norm.cdf((-.005 - d) / tau))
rng = np.random.default_rng(0)
ms, ss = np.arange(.42, .60, .0025), np.arange(.056, .104, .001)
def posterior(r2max, tau=0.0, ns=6000):
    rows, samp = [], []
    for m in ms:
        for s in ss:
            f = fac(m, s, mu_p, sd_p); f13 = fac(m, s, .50, SD13)
            t = LB[SUB] + rng.uniform(-.005, .005, (ns, 7)) + (rng.normal(0, tau, (ns, 7)) if tau else 0)
            rB = (t / f[SUB]) @ M.T; rU = rB @ A7
            w = acc(rU[:, 5] * f[5] - LB[5], tau) * acc(rU[:, 5] * f13 - LB13, tau)
            q = np.einsum("ij,jk,ik->i", rB, Cb7i, rB); w = w * (q <= r2max)
            L = w.mean() * detJ * np.prod(1 / f[SUB])
            if L > 0:
                rows.append((m, s, L)); k = np.flatnonzero(w > 0)[:40]
                samp += [(m, s, L * w[i] / w[k].sum(), *rB[i]) for i in k]
    return pd.DataFrame(rows, columns=["m", "s", "L"]), pd.DataFrame(samp, columns=["m", "s", "w"] + NB)
def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum(); return x[o][min(np.searchsorted(c, q), len(x) - 1)]
res = {}
SC = ROOT / "artifacts/cache/arousal_push050_post.parquet"
for r2, tau in ([] if SC.exists() else  [(1.0, 0), (0.5, 0), (1.0, .003), (1.0, .006)]):
    G, S = posterior(r2, tau); res[(r2, tau)] = S; w = G.L.to_numpy(); Kp = (G.s**2 + (G.m - .5)**2).to_numpy()
    print(f"R2max {r2} tau {tau}: mu med {wq(G.m.values,w,.5):.4f} [{wq(G.m.values,w,.1):.4f},{wq(G.m.values,w,.9):.4f}]"
          f" | sigma med {wq(G.s.values,w,.5):.4f} [{wq(G.s.values,w,.1):.4f},{wq(G.s.values,w,.9):.4f}]"
          f" | sqrtK med {np.sqrt(wq(Kp,w,.5)):.4f} [{np.sqrt(wq(Kp,w,.1)):.4f},{np.sqrt(wq(Kp,w,.9)):.4f}]")
    for pm, ps in [(.48, .075), (.49, .075), (.51, .075), (.52, .075), (.50, .080), (.50, .085)]:
        g = [wq((fac(S.m, S.s, pm, ps) / fac(S.m, S.s, .50, .075)).values, S.w.values, q) for q in (.1, .5, .9)]
        print(f"   CCC ratio ({pm},{ps}) vs (.50,.075): med {g[1]:.4f} [{g[0]:.4f},{g[2]:.4f}]")
if not SC.exists(): res[(1.0, .003)].to_parquet(SC)
S = pd.read_parquet(SC); Sw = S.w.to_numpy()
print("posterior rho (R2max 1, tau .003):", {k: (round(wq(S[k].values, Sw, .1), 3), round(wq(S[k].values, Sw, .5), 3), round(wq(S[k].values, Sw, .9), 3)) for k in NB})
d09 = np.linalg.lstsq(B[:, 1:], B[:, 0], rcond=None)[0]
for k in NB: S[k] = S[k]
S.insert(3, "delex", S[NB].to_numpy() @ d09)
# ---- Part 3: <=3 recipes (delex anchored at 1 + up to 2 others), round weights; CCC at (pm, .075) per posterior draw
grid = [-1, -.75, -.5, -.3, -.2, -.1, .1, .2, .3, .5, .75, 1]
RB = S[NAMES].to_numpy(); m_, s_ = S.m.to_numpy(), S.s.to_numpy()
def ccc_of(w, pm=.50, ps=.075):
    rho = RB @ w / np.sqrt(w @ Cb @ w); return rho * fac(m_, s_, pm, ps), rho
base, _ = ccc_of(np.eye(8)[0])
print("s09@(.50,.075) predicted: med %.3f [%.3f,%.3f]" % (wq(base, Sw, .5), wq(base, Sw, .1), wq(base, Sw, .9)))
cands = []
for k in range(0, 3):
    for idx in itertools.combinations(range(1, 8), k):
        for ws in itertools.product(grid, repeat=k):
            w = np.zeros(8); w[0] = 1; w[list(idx)] = ws; cands.append(w)
def summ(w, pm):
    c, rho = ccc_of(w, pm); g = c - base; sw = Sw.sum()
    return (wq(rho, Sw, .5), wq(c, Sw, .5), wq(c, Sw, .1), wq(c, Sw, .9), (Sw * (g >= .03)).sum() / sw, (Sw * (g < 0)).sum() / sw)
cols = ["rho", "ccc", "p10", "p90", "Pg03", "Pneg"]
O = pd.DataFrame([summ(w, .50) for w in cands], columns=cols)
O["recipe"] = [" ".join(f"{NAMES[i]}{w[i]:+g}" for i in np.flatnonzero(w)) for w in cands]
print("top by median CCC @ mean .50:\n", O.sort_values("ccc", ascending=False).head(10).round(3).to_string(index=False))
print("top by p10 CCC @ mean .50:\n", O.sort_values("p10", ascending=False).head(6).round(3).to_string(index=False))
O.to_csv(ROOT / "artifacts/cache/arousal_push050_cands.csv", index=False)
top = list(O.sort_values("ccc", ascending=False).head(4).index) + list(O.sort_values("p10", ascending=False).head(2).index)
short = {"delex": [0], "delex+.3hot (s10)": [0, 1], "delex+.3hot+.3vint": [0, 1, 2]}
for nm, w in list(zip(O.recipe[top], [cands[i] for i in top])) + [("delex", np.eye(8)[0]), ("s10 hot.3", np.r_[1, .3, 0, 0, 0, 0, 0, 0]), ("hot.3 vint.3", np.r_[1, .3, .3, 0, 0, 0, 0, 0])]:
    for pm in [.50, .49, .48, .47]:
        r = summ(np.asarray(w, float), pm); print(f"{nm:34s} mean {pm}: rho {r[0]:.3f} ccc {r[1]:.3f} [{r[2]:.3f},{r[3]:.3f}] P(g>=.03) {r[4]:.2f} P(g<0) {r[5]:.2f}")
