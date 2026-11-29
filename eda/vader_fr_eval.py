"""VADER-FR (vaderSentiment-fr, MIT, rule-based lexicon, no training) as a second French instrument on fr2_noglove_t."""
import warnings; warnings.filterwarnings("ignore")
import time, numpy as np, pandas as pd
from vaderSentiment_fr.vaderSentiment import SentimentIntensityAnalyzer
from hk import config as C
from hk.data import _load
from hk.unsup import RECIPES
from hk import valence_nrc as V
df = _load(C.TEST_FILE, None)
txt = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"].reindex(df["id"]).fillna("").to_numpy()
src = df.source.astype(str).to_numpy(); fr = np.isin(src, ["assemblee", "senat"]); an = src == "assemblee"
va = SentimentIntensityAnalyzer(); t0 = time.time()
vfr = np.full(len(df), np.nan); idx = np.flatnonzero(fr)
vfr[idx] = [va.polarity_scores(t)["compound"] for t in txt[idx]]
print(f"VADER-FR calculé en {time.time()-t0:.0f}s | non nul : {np.mean(vfr[idx] != 0):.1%} | corr avec nrc_V_mean (FR) {np.corrcoef(vfr[idx], df['nrc_V_mean'].to_numpy()[idx])[0,1]:.3f}")
np.save("data/external/vader_fr_test.npy", vfr)
zs = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
basis = {"nrc_raw": (RECIPES["valence"]["nrc_raw"](df), 0.411), "lex_glove": (RECIPES["valence"]["lex_glove"](df), 0.441),
         "eb_mom": (RECIPES["valence"]["eb_mom"](df), 0.4175), "negint": (RECIPES["valence"]["negint"](df), 0.459),
         "s09": (RECIPES["valence"]["negint_glove_fr"](df), 0.50 / 0.958), "s10": (V.score2(df), 0.54 / 0.958),
         "s11": (V.score3(df), 0.52 / 0.958), "s13": (V.score6(df), 0.56 / 0.958)}
Rm = np.column_stack([zs(v) for v, _ in basis.values()]); cv = np.array([c for _, c in basis.values()])
w = np.linalg.solve(np.corrcoef(Rm, rowvar=False), cv); best = np.sqrt(cv @ w); combo = Rm @ w
pred = lambda x: np.corrcoef(x, combo)[0, 1] * best
base = V.score6(df)
sp = lambda a, b, m=slice(None): pd.Series(a[m]).corr(pd.Series(b[m]), method="spearman")
print(f"s13 (fr2_noglove_t) : partie prévisible {pred(base):.3f}  [base à 8 recettes, max atteignable {best:.3f}]")
def add_fr(b, inst, beta):
    out = b.copy(); f = fr & np.isfinite(inst); blk = out[f]; mu, sd = blk.mean(), blk.std()
    new = (blk - mu) / sd + beta * zs(inst[f]); out[f] = zs(new) * sd + mu; return out
for beta in (0.3, 0.5, 1.0):
    x = add_fr(base, vfr, beta)
    print(f"s13 + VADER-FR β={beta}  partie prévisible {pred(x):.3f} | Spearman avec s13 tout {sp(x, base):.3f} | Assemblée {sp(x, base, an):.3f}")
