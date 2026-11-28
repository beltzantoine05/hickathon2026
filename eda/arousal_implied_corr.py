"""Arousal: LB-implied correlations (CCC = rho * scale factor) for s01/s02/s03/s05/s08, then projections.
No target used. Run: .venv/bin/python eda/arousal_implied_corr.py"""
import json, numpy as np, pandas as pd
from hk import config as C
from hk.data import _prepared
from hk.unsup import RECIPES, rescale
from hk import arousal_composite as AC, arousal_dom as AD

df = _prepared(C.TEST_FILE); R = RECIPES["arousal"]
raw = {"nrc": R["nrc_raw"](df), "lexg": R["lex_glove"](df), "eb": R["eb_mom"](df),
       "comp": R["composite"](df)}
st = AD.load(); raw["z6"] = AC._z(AD._z6_raw(df, st), *st["z6"])
sa = AC.load(); comps = AC._components(AC._raw_parts(df, sa["glob_mean"], sa["src_stats"]), sa["z"])
zc = {k: AC._z(comps[k], *sa["zc"][k]) for k in AC.COMPONENTS}
raw["compdom"] = (5 * raw["comp"] + raw["z6"]) / 6
def sub(x, m=None, s=None):
    x = np.where(np.isnan(x), np.nanmean(x), x); return np.round(rescale(x, m, s, float(np.mean(x)), float(np.std(x))), 3)
S = {"s01": (sub(raw["nrc"]), .13), "s02": (sub(raw["lexg"], .50, .02), .12), "s03": (sub(raw["eb"], .545, .027), .09),
     "s05": (sub(raw["comp"], .50, .055), .40), "s08": (sub(raw["compdom"], .50, .055), .35)}
names = list(S); P = np.stack([S[k][0] for k in names]); lb = np.array([S[k][1] for k in names])
mu, sd = P.mean(1), P.std(1)
Cm = np.corrcoef(P); Ci = np.linalg.pinv(Cm)
# basis for projections (raw vectors), corr with submissions ~1
B = {k: np.where(np.isnan(raw[k]), np.nanmean(raw[k]), raw[k]) for k in ["nrc", "lexg", "eb", "comp", "z6"]}
print("corr(sub,raw):", [round(np.corrcoef(P[i], B[k])[0, 1], 4) for i, k in enumerate(["nrc", "lexg", "eb", "comp"])],
      "| corr(lex comp, eb)=%.4f" % np.corrcoef(zc["lex"], B["eb"])[0, 1])
print("sub corr matrix:\n", pd.DataFrame(Cm, names, names).round(3).to_string())
Xb = np.stack([(v - v.mean()) / v.std() for v in B.values()]); Cb = np.corrcoef(Xb)
def r_basis(r):  # r over s01,s02,s03,s05,s08 -> r over nrc,lexg,eb,comp,z6
    rb = r[[0, 1, 2, 3]].copy()
    sc, sz = B["comp"].std(), 1.0; scd = raw["compdom"].std()
    # corr(y,compdom)*sd(compdom) = (5 sd(comp) r_comp + r_z6)/6
    rz6 = 6 * r[4] * scd - 5 * sc * r[3]
    return np.append(rb, rz6)
def rho_of(w, rb):  # w on standardised basis
    return w @ rb / np.sqrt(w @ Cb @ w)
sdc = B["comp"].std(); el = np.corrcoef(Xb[2], Xb[3])[0, 1]
# candidate weights (standardised basis nrc,lexg,eb,comp,z6). comp = mean of 5 z; lex comp ~ eb
cand = {"a_no_lex": np.array([0, 0, -1, 5 * sdc, 0]), "b_lex_half": np.array([0, 0, -0.5, 5 * sdc, 0]),
        "s05": np.array([0, 0, 0, 1., 0])}
rng = np.random.default_rng(0)
ms, ss = np.arange(.40, .66, .005), np.arange(.005, .151, .0025)
def implied(m, s, l):
    return l * (s**2 + sd**2 + (m - mu)**2) / (2 * s * sd)
feas, rows = [], []
for m in ms:
    for s in ss:
        ok = 0
        for _ in range(40):
            r = implied(m, s, lb + rng.uniform(-.005, .005, 5))
            if np.all(np.abs(r) <= 1) and r @ Ci @ r <= 1: ok += 1
        if ok: feas.append((m, s, ok / 40))
F = np.array(feas); print(f"feasible (m,s) points: {len(F)}; m {F[:,0].min():.3f}-{F[:,0].max():.3f}, s {F[:,1].min():.4f}-{F[:,1].max():.4f}")
wF = F[:, 2] / F[:, 2].sum()
print("weighted mean m=%.3f s=%.4f" % (wF @ F[:, 0], wF @ F[:, 1]))
R0 = np.array([implied(m, s, lb) for m, s, _ in F]); print("implied rho (median [p10,p90]):")
for i, k in enumerate(names): print(f"  {k}: {np.median(R0[:,i]):.3f} [{np.percentile(R0[:,i],10):.3f},{np.percentile(R0[:,i],90):.3f}]")
RB = np.array([r_basis(r) for r in R0]); print("basis rho median (nrc,lexg,eb,comp,z6):", np.median(RB, 0).round(3))
def ccc(rho, m, s, pm=.50, ps=.055): return 2 * rho * s * ps / (s**2 + ps**2 + (m - pm)**2)
# best linear combos
def best(rb, idx):
    w = np.zeros(5); sub_ = np.ix_(idx, idx); w[idx] = np.linalg.solve(Cb[sub_], rb[idx]); return w
out = {k: [] for k in ["a_no_lex", "b_lex_half", "c_best4", "s05", "c_fixed"]}
Wc = []
for (m, s, _), rb in zip(F, RB): Wc.append(best(rb, [0, 1, 2, 3]))
wfix = np.median([w / w[3] for w in Wc], 0); print("best4 weights (std basis, comp=1) median:", wfix.round(3))
print("  as share of comp-std units: nrc %.2f lexg %.2f eb %.2f" % tuple(wfix[:3]))
sim = {k: [] for k in out}
for (m, s, _) in F:
    for _ in range(20):
        e = rng.uniform(-.02, .02, 5); r = implied(m, s, lb + e)
        if not (np.all(np.abs(r) <= 1.2)): continue
        rb = r_basis(r); base = ccc(rho_of(cand["s05"], rb), m, s)
        for k, w in [("a_no_lex", cand["a_no_lex"]), ("b_lex_half", cand["b_lex_half"]), ("c_best4", best(rb, [0, 1, 2, 3])), ("c_fixed", wfix), ("s05", cand["s05"])]:
            sim[k].append(ccc(rho_of(w, rb), m, s) - base)
for (m, s, _), rb in zip(F, RB):
    for k, w in [("a_no_lex", cand["a_no_lex"]), ("b_lex_half", cand["b_lex_half"]), ("c_best4", best(rb, [0, 1, 2, 3])), ("c_fixed", wfix), ("s05", cand["s05"])]:
        out[k].append(ccc(rho_of(w, rb), m, s))
for k in out:
    g = np.array(sim[k]); v = np.array(out[k])
    print(f"{k:11s} pred {np.median(v):.3f} [{np.percentile(v,10):.3f},{np.percentile(v,90):.3f}]  P(gain>0)={np.mean(g>0):.2f} P(gain>=.03)={np.mean(g>=.03):.2f}")
print("--- simple candidates (std basis nrc,lexg,eb,comp) ; scale variants of s05")
simple = {"comp-0.4nrc": [-.4, 0, 0, 1, 0], "comp+.25lexg-.5nrc": [-.5, .25, 0, 1, 0], "comp+.2lexg-.3nrc-.2eb": [-.3, .2, -.2, 1, 0],
          "comp+.3lexg-.3nrc-.3eb": [-.3, .3, -.3, 1, 0], "comp-.25nrc-.25eb": [-.25, 0, -.25, 1, 0]}
rng = np.random.default_rng(1)
for k, w in simple.items():
    w = np.array(w, float); v, g = [], []
    for (m, s, _) in F:
        v.append(ccc(rho_of(w, r_basis(implied(m, s, lb))), m, s))
        for _ in range(10):
            rb = r_basis(implied(m, s, lb + rng.uniform(-.02, .02, 5)))
            g.append(ccc(rho_of(w, rb), m, s) - ccc(rho_of(cand["s05"], rb), m, s))
    g = np.array(g); print(f"{k:24s} pred {np.median(v):.3f} [{np.percentile(v,10):.3f},{np.percentile(v,90):.3f}] P>0 {np.mean(g>0):.2f} P>=.03 {np.mean(g>=.03):.2f} spearman-ish corr w/ comp {w@Cb[:,3]/np.sqrt(w@Cb@w):.3f}")
for ps in [.045, .055, .065, .075]:
    v = [ccc(rho_of(cand["s05"], r_basis(implied(m, s, lb))), m, s, .50, ps) for m, s, _ in F]
    print(f"s05 at sd {ps}: median {np.median(v):.3f} p10 {np.percentile(v,10):.3f}")
