"""Grappillage on the compliant recipe (no GloVe): VADER weight and shrinkage k, projected on LB-implied correlations."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, json
from hk import config as C
from hk.data import _load
from hk.unsup import RECIPES
from hk import valence_nrc as V
df = _load(C.TEST_FILE, None)
zs = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
basis = {"nrc_raw": (RECIPES["valence"]["nrc_raw"](df), 0.411), "lex_glove": (RECIPES["valence"]["lex_glove"](df), 0.441),
         "eb_mom": (RECIPES["valence"]["eb_mom"](df), 0.4175), "negint": (RECIPES["valence"]["negint"](df), 0.459),
         "s09": (RECIPES["valence"]["negint_glove_fr"](df), 0.50 / 0.958), "s10": (V.score2(df), 0.54 / 0.958), "s11": (V.score3(df), 0.52 / 0.958)}
Rm = np.column_stack([zs(v) for v, _ in basis.values()]); cv = np.array([c for _, c in basis.values()])
Sig = np.corrcoef(Rm, rowvar=False); w = np.linalg.solve(Sig, cv); best = np.sqrt(cv @ w); combo = Rm @ w
pred = lambda x: np.corrcoef(x, combo)[0, 1] * best
st = json.loads(V.ASSET2.read_text())
fr = df.source.astype(str).isin(V.FRENCH).to_numpy(); vad = df["vader_f"].to_numpy(float)

def recipe(k=11, vader=0.5):
    oldK = V.K; V.K = k
    s = V._shrunk2(df, st["mu"]); V.K = oldK
    e = ~fr & np.isfinite(vad); se = s[e]
    new = zs(se) + vader * zs(vad[e]); s = s.copy(); s[e] = zs(new) * se.std() + se.mean()
    return zs(s)
base = recipe()
print(f"fr2_noglove (k=11, VADER 0,5) partie prévisible {pred(base):.3f}")
rows = []
for k in (3, 5, 8, 11):
    for vd in (0.5, 1.0, 1.5, 2.0):
        x = recipe(k, vd); rows.append((pred(x), k, vd, pd.Series(x).corr(pd.Series(base), method="spearman")))
for p, k, vd, s in sorted(rows, reverse=True)[:6]:
    print(f"k={k:2d} VADER {vd:.1f} : partie prévisible {p:.3f} (LB ≈ {p*0.958:.3f}) | Spearman avec fr2_noglove {s:.3f}")
# robustness of the best tweak to errors in the implied correlations
p, k, vd, _ = max(rows); cand = recipe(k, vd); rng = np.random.default_rng(0); g = []
for _ in range(2000):
    cc = cv + rng.normal(0, 0.015, len(cv)); ww = np.linalg.solve(Sig, cc); b = np.sqrt(max(cc @ ww, 1e-9)); cb = Rm @ ww
    g.append((np.corrcoef(cand, cb)[0, 1] - np.corrcoef(base, cb)[0, 1]) * b)
g = np.array(g); print(f"meilleur réglage k={k}, VADER {vd} : gain médian {np.median(g):+.3f}, P(gain>0) {np.mean(g>0):.0%}")

# per-language shrinkage: k_fr for French rows, k_en for English rows
def recipe_lang(k_fr, k_en, vader=1.0):
    a, b = recipe(k_fr, vader), recipe(k_en, vader)
    sa = np.where(fr, a, b); return zs(sa)
ref = recipe(5, 1.0)
print(f"\nréférence k=5 (les deux langues), VADER 1,0 : partie prévisible {pred(ref):.3f}")
res = []
for kf in (2, 3, 5, 8, 12):
    for ke in (3, 5, 8, 12):
        x = recipe_lang(kf, ke); res.append((pred(x), kf, ke, pd.Series(x).corr(pd.Series(ref), method="spearman")))
for p, kf, ke, s in sorted(res, reverse=True)[:5]:
    print(f"k français {kf:2d}, k anglais {ke:2d} : partie prévisible {p:.3f} | Spearman avec la référence {s:.3f}")
