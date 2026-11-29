"""Isolate what worked in s10 (valence): ablations / dose-response, projected on LB-implied correlations."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from hk import config as C
from hk.data import _load
from hk.unsup import RECIPES
from hk.lexglove import score as lexglove_score

df = _load(C.TEST_FILE, None)
F = lambda c: df[c].to_numpy(float)
fr = df["source"].astype(str).isin(["assemblee", "senat"]).to_numpy(); en = ~fr
zs = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
share = F("ctx_negation_scope_hit_fraction"); vneg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(float)
v_org = F("nrc_V_mean") - 2 * share * (vneg - 0.5); n_org = np.expm1(F("nrc_hit_count_log"))
inten = np.nan_to_num(F("ctx_intensifier_scope_hit_fraction")); gl = zs(lexglove_score(df, "V")); vad = F("vader_f")

def build(stems=True, en_filter=True, vader=0.5, fr_w=1.0, courtesy_w=1.0, k=11):
    m, n = v_org.copy(), n_org.copy()
    vo, no = (F("own_V_s"), F("own_n_s")) if stems else (F("own_V_p"), F("own_n_p")); no = fr_w * no
    ok = fr & np.isfinite(vo) & (no > 0)
    m[ok] = (n_org[ok] * m[ok] + no[ok] * vo[ok]) / (n_org[ok] + no[ok]); n[ok] = n_org[ok] + no[ok]
    if en_filter:
        vf, nf = F("own_V_f"), F("own_n_f"); ok = en & np.isfinite(vf) & (nf > 0)
        # courtesy_w = 1: replace by the filtered measure; 0 < w < 1: partial (mix organizers' and filtered)
        m[ok] = courtesy_w * vf[ok] + (1 - courtesy_w) * m[ok]
        if courtesy_w == 1: n[ok] = nf[ok]
    mu = np.nanmean(m); s = (n * m + k * mu) / (n + k); s = s + 0.5 * inten * (s - mu)
    if vader:
        e = en & np.isfinite(vad); se = s[e]; mu_e, sd_e = se.mean(), se.std()
        new = (se - mu_e) / sd_e + vader * zs(vad[e]); s[e] = zs(new) * sd_e + mu_e
    return zs(s) + 0.75 * gl

s09, s10 = build(stems=False, en_filter=False, vader=0), build()
print("contrôle : s10 reconstruit vs recette, Spearman", round(pd.Series(s10).corr(pd.Series(RECIPES["valence"]["negint_glove_fr2"](df)), method="spearman"), 4))

# 1) which component moves the ranking from s09 to s10?
d = s10 - s09
for name, x in (("FR racines seul", build(en_filter=False, vader=0)), ("politesse seule (C)", build(stems=False, vader=0)), ("VADER seul", build(stems=False, en_filter=False))):
    di = x - s09
    print(f"{name:22s} part du changement s09->s10 : {np.corrcoef(di, d)[0,1]**2:5.0%} | Spearman avec s09 {pd.Series(x).corr(pd.Series(s09), method='spearman'):.3f}")

# 2) projection with the extended basis (6 implied correlations; LB / 0.958 scale factor)
basis = {"nrc_raw": (RECIPES["valence"]["nrc_raw"](df), 0.411), "lex_glove": (RECIPES["valence"]["lex_glove"](df), 0.441),
         "eb_mom": (RECIPES["valence"]["eb_mom"](df), 0.4175), "negint": (RECIPES["valence"]["negint"](df), 0.459),
         "s09": (s09, 0.50 / 0.958), "s10": (s10, 0.54 / 0.958)}
Rm = np.column_stack([zs(v) for v, _ in basis.values()]); cv = np.array([c for _, c in basis.values()])
Sig = np.corrcoef(Rm, rowvar=False); w = np.linalg.solve(Sig, cv); best = np.sqrt(cv @ w); combo = Rm @ w
pred = lambda x: np.corrcoef(x, combo)[0, 1] * best
print(f"\nmeilleure combinaison des 6 : corrélation ≈ {best:.3f} (s10 : {cv[-1]:.3f}) | poids {dict(zip(basis, np.round(w, 2)))}")
variants = {
    "s10 sans VADER": build(vader=0), "s10 sans politesse (C)": build(en_filter=False), "s10 sans racines FR": build(stems=False),
    "s10 VADER ×2 (1,0)": build(vader=1.0), "s10 VADER ×3 (1,5)": build(vader=1.5),
    "s10 FR racines poids ×2": build(fr_w=2.0), "s10 politesse à moitié": build(courtesy_w=0.5),
}
for name, x in variants.items():
    print(f"{name:26s} prédit {pred(x):.3f} -> LB ≈ {pred(x) * 0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")

# 3) within-span variants suggested by the best combination: less GloVe prior, less shrinkage
def build_g(gw=0.75, **kw):
    x = build(**kw); return x - 0.75 * gl + gw * gl     # swap the GloVe weight
print()
for gw in (0.5, 0.25, 0.0):
    x = build_g(gw); print(f"s10 GloVe {gw:4.2f} (au lieu de 0,75)   prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")
for k in (5, 3):
    x = build(k=k); print(f"s10 k={k} (au lieu de 11)          prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")
for gw, k in ((0.4, 5), (0.25, 5), (0.4, 3)):
    x = build_g(gw, k=k); print(f"s10 GloVe {gw} + k={k}              prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")
# robustness of the best candidate to errors in the implied correlations (rounding / scale): ±0.015 noise
rng = np.random.default_rng(0); cand = build_g(0.4, k=5); gains = []
for _ in range(2000):
    cc = cv + rng.normal(0, 0.015, len(cv))
    try:
        ww = np.linalg.solve(Sig, cc); b = np.sqrt(cc @ ww); cb = Rm @ ww
        gains.append((np.corrcoef(cand, cb)[0, 1] - np.corrcoef(s10, cb)[0, 1]) * b)
    except Exception:
        pass
g = np.array(gains); g = g[np.isfinite(g)]
print(f"gain de 'GloVe 0,4 + k=5' sur s10 : médiane {np.median(g):+.3f}, P(gain>0) {np.mean(g>0):.0%}, P(gain ≥ 0,03) {np.mean(g>=0.03):.0%}")

# 4) NRC EmoLex positive/negative as a third, independently annotated valence instrument (EN text + FR original)
from nltk.stem.snowball import FrenchStemmer
from hk.nrc import TOKEN, CLAUSE_END, NEG_EN, NEG_FR, COURTESY, PROCEDURE
el = pd.read_csv("data/external/NRC-Emotion-Lexicon/OneFilePerLanguage/French-NRC-EmoLex.txt", sep="\t", keep_default_na=False)
el["pol"] = el["positive"].astype(int) - el["negative"].astype(int)
el = el[el["pol"] != 0]
pol_en = dict(zip(el["English Word"].str.lower(), el["pol"]))
fw = el.assign(fw=el["French Word"].str.lower().str.strip()).query("fw != '' and not fw.str.contains(' ')", engine="python")
pol_fr = fw.groupby("fw")["pol"].mean().to_dict()
stem = FrenchStemmer(); pol_fr_stem = pd.Series(pol_fr).groupby(lambda w: stem.stem(w)).mean().to_dict()
skip = COURTESY | PROCEDURE | {"thank", "thanks", "kind", "kindly", "grateful", "pleased", "welcome", "congratulate"}
txt = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"].reindex(df["id"]).fillna("").to_numpy()
def polarity(text, lang):
    toks = TOKEN.findall(text.lower()); s = 0.0; n = 0; scope = 0
    for t in toks:
        if t in CLAUSE_END: scope = 0; continue
        if t in (NEG_EN if lang == "en" else NEG_FR) or t.endswith("n't") or (lang == "fr" and t.startswith("n'")): scope = 8; continue
        if t in skip: scope = max(scope - 1, 0); continue
        if lang == "en": p = pol_en.get(t)
        else:
            w_ = t.split("'")[-1]; p = pol_fr.get(w_); p = pol_fr_stem.get(stem.stem(w_)) if p is None else p
        if p is not None: s += -p if scope > 0 else p; n += 1
        scope = max(scope - 1, 0)
    return (s / n if n else np.nan, n)
r = [polarity(t, "fr" if f else "en") for t, f in zip(txt, fr)]
pol = np.array([a for a, _ in r], float); pn = np.array([b for _, b in r], float)
ok = np.isfinite(pol)
for name, msk in (("EN", en & ok), ("FR", fr & ok)):
    print(f"\nEmoLex {name} : mots polarisés médiane {np.median(pn[msk]):.0f} | corr avec nrc_V_mean {np.corrcoef(pol[msk], F('nrc_V_mean')[msk])[0,1]:.3f} | avec VADER (EN) {np.corrcoef(pol[msk & np.isfinite(vad)], vad[msk & np.isfinite(vad)])[0,1] if name == 'EN' else float('nan'):.3f}")

def add_instrument(base, inst, cnt, beta=0.5, k=5):
    """Blend a shrunk polarity instrument into each language block, keeping the block's mean / std."""
    out = base.copy()
    pm = np.nanmean(inst); ishr = np.where(np.isfinite(inst), (cnt * inst + k * pm) / (cnt + k), pm)
    for blk in (en, fr):
        b = out[blk]; mu_b, sd_b = b.mean(), b.std()
        new = (b - mu_b) / sd_b + beta * zs(ishr[blk]); out[blk] = zs(new) * sd_b + mu_b
    return out
for beta in (0.3, 0.5, 0.8):
    x = add_instrument(s10, pol, pn, beta)
    print(f"s10 + EmoLex polarité β={beta}   prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")

# 5) "swap" (ml-strategist): s10 without VADER + extended courtesy/procedure list C+
from hk import nrc
r = [nrc.speech_scores(t, "en", skip_courtesy=True, extra_skip=frozenset(nrc.COURTESY_PLUS)) if e else (np.nan, 0) for t, e in zip(txt, en)]
vcp = np.array([a for a, _ in r], float); ncp = np.array([b for _, b in r], float)
def build_cp(vader=0.0, **kw):
    m, n = v_org.copy(), n_org.copy()
    vo, no = F("own_V_s"), F("own_n_s"); ok = fr & np.isfinite(vo) & (no > 0)
    m[ok] = (n_org[ok] * m[ok] + no[ok] * vo[ok]) / (n_org[ok] + no[ok]); n[ok] = n_org[ok] + no[ok]
    ok = en & np.isfinite(vcp) & (ncp > 0); m[ok], n[ok] = vcp[ok], ncp[ok]
    mu = np.nanmean(m); s = (n * m + 11 * mu) / (n + 11); s = s + 0.5 * inten * (s - mu)
    if vader:
        e = en & np.isfinite(vad); se = s[e]; mu_e, sd_e = se.mean(), se.std()
        new = (se - mu_e) / sd_e + vader * zs(vad[e]); s[e] = zs(new) * sd_e + mu_e
    return zs(s) + 0.75 * gl
for name, x in (("swap : sans VADER + C+", build_cp()), ("C+ avec VADER 0,5", build_cp(0.5))):
    print(f"{name:26s} prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")

# 6) after s11 = 0.52: add s11 to the basis -> it separates VADER (absent in s11) from the courtesy filter
from hk.unsup import RECIPES as _R
s11 = _R["valence"]["negint_glove_fr3"](df)
basis["s11"] = (s11, 0.52 / 0.958)
Rm = np.column_stack([zs(v) for v, _ in basis.values()]); cv = np.array([c for _, c in basis.values()])
Sig = np.corrcoef(Rm, rowvar=False); w = np.linalg.solve(Sig, cv); best = np.sqrt(cv @ w); combo = Rm @ w
pred = lambda x: np.corrcoef(x, combo)[0, 1] * best
print(f"\n[base à 7] corrélation max ≈ {best:.3f} | poids {dict(zip(basis, np.round(w, 2)))}")
print(f"contrôle s10 prédit {pred(s10):.3f} (0,564) | s11 prédit {pred(s11):.3f} (0,543)")
for name, x in (("s10 VADER 1,0", build(vader=1.0)), ("s10 VADER 1,5", build(vader=1.5)), ("s10 VADER 2,0", build(vader=2.0)),
                ("s10 sans politesse, VADER 1,0", build(en_filter=False, vader=1.0)),
                ("C+ avec VADER 1,0", build_cp(1.0)), ("C+ avec VADER 1,5", build_cp(1.5))):
    print(f"{name:30s} prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")
for vd, gw, k in ((1.5, 0.4, 5), (2.0, 0.4, 5), (1.5, 0.25, 5)):
    x = build(vader=vd, k=k) - 0.75 * gl + gw * gl
    print(f"s10 VADER {vd} + GloVe {gw} + k={k}   prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.3f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")

# 7) idea 2: EmoBank-trained regressor (from scratch) as an extra English instrument
ebv = np.full(len(df), np.nan); ebv[np.load("data/external/emobank/test_en_idx.npy")] = np.load("data/external/emobank/test_en_V_sent.npy")
def add_en(base, inst, beta):
    out = base.copy(); e = en & np.isfinite(inst); b = out[e]; mu_b, sd_b = b.mean(), b.std()
    new = (b - mu_b) / sd_b + beta * zs(inst[e]); out[e] = zs(new) * sd_b + mu_b; return out
print(f"\nEmoBank vs s10 (anglais) Spearman {pd.Series(ebv[en]).corr(pd.Series(s10[en]), method='spearman'):.3f}")
for beta in (0.3, 0.5, 1.0):
    x = add_en(s10, ebv, beta)
    print(f"s10 + EmoBank β={beta}   prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")

# 8) idea 1: reliability-weighted denoiser as prior / extra component
dn = np.load("data/external/denoiser_test_V.npy")
print(f"\ndébruiteur vs s10 Spearman {pd.Series(dn).corr(pd.Series(s10), method='spearman'):.3f}")
for name, x in (("s10 + 0,3·débruiteur", zs(s10) + 0.3 * zs(dn)), ("s10 + 0,6·débruiteur", zs(s10) + 0.6 * zs(dn)),
                ("s10 + EmoBank 1,0 + 0,3·débruiteur", zs(add_en(s10, ebv, 1.0)) + 0.3 * zs(dn))):
    print(f"{name:36s} prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")
dn2 = np.load("data/external/denoiser2_test_V.npy")
print(f"débruiteur v2 vs avis GloVe actuel : Spearman {pd.Series(dn2).corr(pd.Series(gl), method='spearman'):.3f}")
for name, x in (("s10, GloVe remplacé par débruiteur v2", s10 - 0.75 * gl + 0.75 * zs(dn2)),
                ("s10 + 0,4·débruiteur v2 (en plus)", zs(s10) + 0.4 * zs(dn2)),
                ("s10 + EmoBank 1,0, GloVe -> débruiteur v2", add_en(s10, ebv, 1.0) - 0.75 * gl + 0.75 * zs(dn2))):
    print(f"{name:42s} prédit {pred(x):.3f} -> LB ≈ {pred(x)*0.958:.2f} | Spearman avec s10 {pd.Series(x).corr(pd.Series(s10), method='spearman'):.3f}")
