"""Courtesy / procedure words: remove (current C) vs neutralize (count as 0.5) vs penalize (speech score shifted down
by gamma x courtesy share). Projection on LB-implied correlations + readability (Spearman vs fr2_noglove)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from hk import config as C, nrc
from hk.data import _load
from hk.unsup import RECIPES
from hk.valence_nrc import score5, score2, score3
df = _load(C.TEST_FILE, None)
txt = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"].reindex(df["id"]).fillna("").to_numpy()
src = df.source.astype(str).to_numpy(); en = ~np.isin(src, ["assemblee", "senat"]); an = src == "assemblee"
uni, _, _ = nrc.lexicons(); REG = nrc.COURTESY | nrc.PROCEDURE
def scores(text):
    """(neutralized mean, n, courtesy share among lexicon-or-register tokens) for an English speech."""
    toks = nrc.TOKEN.findall(text.lower()); vals = []; reg = 0
    for t in toks:
        if t in REG: vals.append(0.5); reg += 1
        elif t in uni: vals.append(uni[t])
    return (np.mean(vals) if vals else np.nan, len(vals), reg / max(len(vals), 1))
idx = np.flatnonzero(en); r = [scores(txt[i]) for i in idx]
vneu = np.full(len(df), np.nan); nneu = np.zeros(len(df)); share = np.zeros(len(df))
vneu[idx] = [a for a, _, _ in r]; nneu[idx] = [b for _, b, _ in r]; share[idx] = [c for _, _, c in r]
print(f"part moyenne de mots de politesse/procédure (anglais) : {share[en].mean():.1%} | discours avec au moins un : {(share[en] > 0).mean():.1%}")
zs = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
basis = {"nrc_raw": (RECIPES["valence"]["nrc_raw"](df), 0.411), "lex_glove": (RECIPES["valence"]["lex_glove"](df), 0.441),
         "eb_mom": (RECIPES["valence"]["eb_mom"](df), 0.4175), "negint": (RECIPES["valence"]["negint"](df), 0.459),
         "s09": (RECIPES["valence"]["negint_glove_fr"](df), 0.50 / 0.958), "s10": (score2(df), 0.54 / 0.958), "s11": (score3(df), 0.52 / 0.958)}
Rm = np.column_stack([zs(v) for v, _ in basis.values()]); cv = np.array([c for _, c in basis.values()])
w = np.linalg.solve(np.corrcoef(Rm, rowvar=False), cv); best = np.sqrt(cv @ w); combo = Rm @ w
pred = lambda x: np.corrcoef(x, combo)[0, 1] * best
sp = lambda a, b: pd.Series(a).corr(pd.Series(b), method="spearman")
base = score5(df)
print(f"fr2_noglove (politesse retirée)            partie prévisible {pred(base):.3f}")
d2 = df.copy(); d2["own_V_f"] = np.where(en, vneu, d2["own_V_f"].to_numpy(float)); d2["own_n_f"] = np.where(en, nneu, d2["own_n_f"].to_numpy(float))
x = score5(d2); print(f"politesse neutralisée (compte 0,5)          partie prévisible {pred(x):.3f} | Spearman avec fr2_noglove {sp(x, base):.3f}")
for g in (0.5, 1.0, 2.0):
    x = base - g * zs(share) * (share > 0)
    print(f"politesse pénalisée (γ = {g})                partie prévisible {pred(x):.3f} | Spearman avec fr2_noglove {sp(x, base):.3f}")
x = base + 0.5 * zs(share) * (share > 0)
print(f"politesse au contraire valorisée (+0,5)     partie prévisible {pred(x):.3f} | Spearman avec fr2_noglove {sp(x, base):.3f}")
