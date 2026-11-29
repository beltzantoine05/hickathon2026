"""Prototype: VADER-like rules on our French original-text NRC measure (no training): contrast ("mais"),
intensifiers, exclamation emphasis. Compared with the current French measure (own_V_s) inside fr2_noglove."""
import warnings; warnings.filterwarnings("ignore")
import re, numpy as np, pandas as pd
from hk import config as C
from hk.data import _load
from hk.unsup import RECIPES
from hk import nrc
df = _load(C.TEST_FILE, None)
txt = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"].reindex(df["id"]).fillna("").to_numpy()
src = df.source.astype(str).to_numpy(); fr = np.isin(src, ["assemblee", "senat"]); an = src == "assemblee"
uni, mwe, fr_uni = nrc.lexicons()
CONTRAST = {"mais", "pourtant", "cependant", "toutefois", "néanmoins", "or"}
INTENS = {"très", "vraiment", "extrêmement", "profondément", "tellement", "trop", "absolument", "particulièrement", "totalement", "si"}
SENT_END = set(".!?")

def fr_rules(text, contrast=True, intens=True, excl=True):
    toks = nrc.TOKEN.findall(text.lower()); vals, wts = [], []; scope = 0; boost = 1.0; sent = []
    def flush(sent, end):
        k = 1.25 if (excl and end == "!") else 1.0
        for v, w in sent: vals.append(0.5 + k * (v - 0.5)); wts.append(w)
    for t in toks:
        if t in SENT_END:
            flush(sent, t); sent = []; scope = 0; continue
        if t in nrc.CLAUSE_END: scope = 0; continue
        if t in nrc.NEG_FR or t.startswith("n'"): scope = nrc.MAX_SCOPE; continue
        if contrast and t in CONTRAST:
            sent = [(v, w * 0.5) for v, w in sent]; boost = 1.5; continue   # before 'mais' counts less, after more
        if intens and t in INTENS: boost_int = True; continue
        if t in nrc.COURTESY or t in nrc.PROCEDURE: scope = max(scope - 1, 0); continue
        v = nrc._fr_lookup(t.split("'")[-1], fr_uni, stem=True)
        if v is not None:
            if scope > 0: v = 1 - v
            if intens and 'boost_int' in dir() and boost_int: v = 0.5 + 1.3 * (v - 0.5); boost_int = False
            sent.append((min(max(v, 0), 1), boost))
        scope = max(scope - 1, 0)
    flush(sent, ".")
    return (np.average(vals, weights=wts) if vals else np.nan, len(vals))

base = RECIPES["valence"]["fr2_noglove"](df)
idx = np.flatnonzero(fr)
r = [fr_rules(txt[i]) for i in idx]
vr = np.full(len(df), np.nan); nr = np.zeros(len(df)); vr[idx] = [a for a, _ in r]; nr[idx] = [b for _, b in r]
vs = df["own_V_s"].to_numpy(float)
ok = fr & np.isfinite(vr) & np.isfinite(vs)
print(f"règles FR vs mesure FR actuelle (own_V_s) : corrélation {np.corrcoef(vr[ok], vs[ok])[0,1]:.3f} | discours modifiés (|écart|>0,01) {np.mean(np.abs(vr[ok]-vs[ok])>0.01):.1%}")
np.save("data/external/fr_rules_V.npy", vr); np.save("data/external/fr_rules_n.npy", nr)

# variant of fr2_noglove where the French original-text measure follows the rules
from hk.valence_nrc import score5
d2 = df.copy(); d2["own_V_s"] = np.where(np.isfinite(vr), vr, d2["own_V_s"]); d2["own_n_s"] = np.where(np.isfinite(vr), nr, d2["own_n_s"])
var = score5(d2)
sp = lambda a, b, m=slice(None): pd.Series(a[m]).corr(pd.Series(b[m]), method="spearman")
print(f"variante règles FR vs fr2_noglove : Spearman tout {sp(var, base):.3f} | Assemblée {sp(var, base, an):.3f}")
# projection on LB-implied correlations (7-recipe basis from the s10 analysis)
zs = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
from hk.valence_nrc import score2, score3
basis = {"nrc_raw": (RECIPES["valence"]["nrc_raw"](df), 0.411), "lex_glove": (RECIPES["valence"]["lex_glove"](df), 0.441),
         "eb_mom": (RECIPES["valence"]["eb_mom"](df), 0.4175), "negint": (RECIPES["valence"]["negint"](df), 0.459),
         "s09": (RECIPES["valence"]["negint_glove_fr"](df), 0.50 / 0.958), "s10": (score2(df), 0.54 / 0.958), "s11": (score3(df), 0.52 / 0.958)}
Rm = np.column_stack([zs(v) for v, _ in basis.values()]); cv = np.array([c for _, c in basis.values()])
w = np.linalg.solve(np.corrcoef(Rm, rowvar=False), cv); best = np.sqrt(cv @ w); combo = Rm @ w
pred = lambda x: np.corrcoef(x, combo)[0, 1] * best
print(f"partie prévisible : fr2_noglove {pred(base):.3f} | variante règles FR {pred(var):.3f}")
np.save("data/external/var_frrules.npy", var)
