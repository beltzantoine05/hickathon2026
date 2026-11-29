"""Evaluate the Assemblée formula brick (hk/formulas.py) on top of the compliant recipe fr2_noglove."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from hk import config as C
from hk.data import _load
from hk.unsup import RECIPES
from hk.valence_nrc import score5, score2, score3
df = _load(C.TEST_FILE, None)
fv = np.load("data/external/formula_class_V.npy")
src = df.source.astype(str).to_numpy(); an = src == "assemblee"
base = score5(df)
d2 = df.copy(); m = np.isfinite(fv)
d2["own_V_s"] = np.where(m, fv, d2["own_V_s"].to_numpy(float)); d2["own_n_s"] = np.where(m, 1000.0, d2["own_n_s"].to_numpy(float))
var = score5(d2)
sp = lambda a, b, k=slice(None): pd.Series(a[k]).corr(pd.Series(b[k]), method="spearman")
print(f"formules vs fr2_noglove : Spearman tout {sp(var, base):.3f} | Assemblée {sp(var, base, an):.3f} | 10 000 premières {sp(var, base, slice(0, 10000)):.3f}")
zs = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
basis = {"nrc_raw": (RECIPES["valence"]["nrc_raw"](df), 0.411), "lex_glove": (RECIPES["valence"]["lex_glove"](df), 0.441),
         "eb_mom": (RECIPES["valence"]["eb_mom"](df), 0.4175), "negint": (RECIPES["valence"]["negint"](df), 0.459),
         "s09": (RECIPES["valence"]["negint_glove_fr"](df), 0.50 / 0.958), "s10": (score2(df), 0.54 / 0.958), "s11": (score3(df), 0.52 / 0.958)}
Rm = np.column_stack([zs(v) for v, _ in basis.values()]); cv = np.array([c for _, c in basis.values()])
w = np.linalg.solve(np.corrcoef(Rm, rowvar=False), cv); best = np.sqrt(cv @ w); combo = Rm @ w
pred = lambda x: np.corrcoef(x, combo)[0, 1] * best
print(f"partie prévisible : fr2_noglove {pred(base):.3f} | avec formules {pred(var):.3f}")
for name, x in (("fr2_noglove", base), ("avec formules", var)):
    g = 0.47 + 0.075 * zs(x)
    print(f"   {name:14s} 10 000 premières : moyenne {g[:10000].mean():.4f} écart-type {g[:10000].std():.4f}")
np.save("data/external/var_formulas.npy", var)

# softer versions: the formula value is pooled like an extra measurement (weight = n_f words), shrinkage kept
for nf in (5, 10, 20):
    d3 = df.copy()
    vs, ns = d3["own_V_s"].to_numpy(float), d3["own_n_s"].to_numpy(float)
    pooled = np.where(m, (np.nan_to_num(ns) * np.nan_to_num(vs, nan=0.561) + nf * np.nan_to_num(fv)) / (np.nan_to_num(ns) + nf), vs)
    d3["own_V_s"] = pooled; d3["own_n_s"] = np.where(m, np.nan_to_num(ns) + nf, ns)
    x = score5(d3)
    print(f"formule comme mesure en plus (poids {nf:2d} mots) : partie prévisible {pred(x):.3f} | Spearman Assemblée {sp(x, base, an):.3f}")
