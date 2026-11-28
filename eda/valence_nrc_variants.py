"""Evaluate valence variants built on our own NRC scores (hk/nrc.py) against the LB-implied correlations."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from hk import config as C
from hk.data import _load
from hk.unsup import RECIPES, _n_hits

df = _load(C.TEST_FILE, None)
c = {"nrc_raw": 0.411, "lex_glove": 0.441, "eb_mom": 0.4175, "negint": 0.459}
R = pd.DataFrame({k: RECIPES["valence"][k](df) for k in c}); Z = (R - R.mean()) / R.std()
Sig = R.corr().values; cv = np.array(list(c.values())); w = np.linalg.solve(Sig, cv); best = np.sqrt(cv @ w); combo = Z.values @ w
pred = lambda x: np.corrcoef(x, combo)[0, 1] * best
zs = lambda x: (x - np.nanmean(x)) / np.nanstd(x)
fr = df["source"].astype(str).isin(["assemblee", "senat"]).to_numpy()
share = df["ctx_negation_scope_hit_fraction"].to_numpy(float); vn = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(float)
v_org = df["nrc_V_mean"].to_numpy(float) - 2 * share * (vn - 0.5); n_org = _n_hits(df)
inten = np.nan_to_num(df["ctx_intensifier_scope_hit_fraction"].to_numpy(float))
gl = zs(RECIPES["valence"]["lex_glove"](df))

def build(fr_pool=False, en_filter=False, k=11):
    m, n = v_org.copy(), n_org.copy()
    if fr_pool:
        vo, no = df["own_V_p"].to_numpy(float), df["own_n_p"].to_numpy(float)
        ok = fr & np.isfinite(vo) & (no > 0)
        m[ok] = (n_org[ok] * v_org[ok] + no[ok] * vo[ok]) / (n_org[ok] + no[ok]); n[ok] = n_org[ok] + no[ok]
    if en_filter:
        vf, nf = df["own_V_f"].to_numpy(float), df["own_n_f"].to_numpy(float)
        ok = ~fr & np.isfinite(vf) & (nf > 0)
        m[ok], n[ok] = vf[ok], nf[ok]
    mu = np.nanmean(m); s = (n * m + k * mu) / (n + k); s = s + 0.5 * inten * (s - mu)
    return zs(s) + 0.75 * gl

s07 = build()
print(f"s07 reconstruit : partie prévisible {pred(s07):.3f} (référence 0,487)")
for name, kw in (("A  français combiné", dict(fr_pool=True)), ("B  anglais filtré", dict(en_filter=True)), ("C  les deux", dict(fr_pool=True, en_filter=True))):
    x = build(**kw)
    sp = pd.Series(x).corr(pd.Series(s07), method="spearman")
    sp_fr = pd.Series(x[fr]).corr(pd.Series(s07[fr]), method="spearman"); sp_en = pd.Series(x[~fr]).corr(pd.Series(s07[~fr]), method="spearman")
    print(f"{name:22s} partie prévisible {pred(x):.3f} | Spearman avec s07 {sp:.3f} (FR {sp_fr:.3f}, EN {sp_en:.3f})")

# --- round 2 (after s09 = 0.50): variants on top of A
def build2(fr_col="own_V_p", fr_n="own_n_p", en_mode=None, k=11):
    m, n = v_org.copy(), n_org.copy()
    vo, no = df[fr_col].to_numpy(float), df[fr_n].to_numpy(float)
    ok = fr & np.isfinite(vo) & (no > 0)
    m[ok] = (n_org[ok] * v_org[ok] + no[ok] * vo[ok]) / (n_org[ok] + no[ok]); n[ok] = n_org[ok] + no[ok]
    if en_mode:
        vf, nf = df["own_V_f"].to_numpy(float), df["own_n_f"].to_numpy(float)
        ok = ~fr & np.isfinite(vf) & (nf > 0)
        if en_mode == "replace":
            m[ok], n[ok] = vf[ok], nf[ok]
        else:  # pool organizers' measure with the filtered one: courtesy weight halved
            m[ok] = (n_org[ok] * v_org[ok] + nf[ok] * vf[ok]) / (n_org[ok] + nf[ok]); n[ok] = n_org[ok] + nf[ok]
    mu = np.nanmean(m); s = (n * m + k * mu) / (n + k); s = s + 0.5 * inten * (s - mu)
    return zs(s) + 0.75 * gl

s09 = build2()
print(f"\ns09 reconstruit : partie prévisible {pred(s09):.3f}")
for name, kw in (("C  s09 + anglais filtré (remplacement)", dict(en_mode="replace")),
                 ("D  s09 + anglais combiné avec filtré", dict(en_mode="pool")),
                 ("E  s09 avec mesure FR filtrée", dict(fr_col="own_V_f", fr_n="own_n_f"))):
    x = build2(**kw)
    print(f"{name:40s} partie prévisible {pred(x):.3f} | Spearman avec s09 {pd.Series(x).corr(pd.Series(s09), method='spearman'):.3f}")

# --- round 3: NRC v1 as a second, independently annotated instrument (EN on text, FR via v1 French translations)
import re
EXT = "data/external"
v1 = pd.read_csv(f"{EXT}/v1/NRC-VAD-Lexicon/NRC-VAD-Lexicon.txt", sep="\t", header=None, names=["w", "V", "A", "D"], keep_default_na=False)
v1en = dict(zip(v1.w.str.lower(), v1.V))
frl = pd.read_csv(f"{EXT}/v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt", sep="\t", keep_default_na=False)
v1fr = frl.assign(fw=frl["French Word"].str.lower().str.strip()).query("fw != '' and not fw.str.contains(' ')", engine="python").groupby("fw")["Valence"].mean().to_dict()
from hk.nrc import TOKEN, CLAUSE_END, NEG_EN, NEG_FR, COURTESY, PROCEDURE, _fr_lookup
def v1score(text, lang):
    toks = TOKEN.findall(str(text).lower()); vals = []; scope = 0
    for t in toks:
        if t in CLAUSE_END: scope = 0; continue
        if t in (NEG_EN if lang == "en" else NEG_FR) or t.endswith("n't") or (lang == "fr" and t.startswith("n'")): scope = 8; continue
        v = v1en.get(t) if lang == "en" else _fr_lookup(t.split("'")[-1], v1fr)
        if v is not None: vals.append(1 - v if scope > 0 else v)
        scope = max(scope - 1, 0)
    return (np.mean(vals) if vals else np.nan, len(vals))
txt = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"].reindex(df["id"]).to_numpy()
r = [v1score(t, "fr" if f else "en") for t, f in zip(txt, fr)]
v1m = np.array([a for a, _ in r], float); v1n = np.array([b for _, b in r], float)
print(f"\nv1 : corr avec nrc_V_mean EN {np.corrcoef(v1m[~fr & np.isfinite(v1m)], df['nrc_V_mean'].to_numpy()[~fr & np.isfinite(v1m)])[0,1]:.3f} | mots v1 médiane EN {np.median(v1n[~fr]):.0f} FR {np.median(v1n[fr]):.0f}")
def build3(v1_weight=1.0, rows="all"):
    m, n = v_org.copy(), n_org.copy()
    vo, no = df["own_V_p"].to_numpy(float), df["own_n_p"].to_numpy(float)
    ok = fr & np.isfinite(vo) & (no > 0)
    m[ok] = (n_org[ok] * v_org[ok] + no[ok] * vo[ok]) / (n_org[ok] + no[ok]); n[ok] = n_org[ok] + no[ok]
    # v1 is on a different scale: align its mean to the v2 measure before pooling
    v1a = v1m - np.nanmean(v1m) + np.nanmean(m)
    sel = np.isfinite(v1a) & (v1n > 0) & (np.ones_like(fr) if rows == "all" else (~fr if rows == "en" else fr))
    w = v1_weight * v1n
    m[sel] = (n[sel] * m[sel] + w[sel] * v1a[sel]) / (n[sel] + w[sel]); n[sel] = n[sel] + w[sel]
    mu = np.nanmean(m); s = (n * m + 11 * mu) / (n + 11); s = s + 0.5 * inten * (s - mu)
    return zs(s) + 0.75 * gl
for name, kw in (("F  s09 + v1 sur tous les discours", dict()), ("G  s09 + v1 anglais seulement", dict(rows="en")), ("H  s09 + v1 français seulement", dict(rows="fr")), ("I  s09 + v1 tous, poids 0,5", dict(v1_weight=0.5))):
    x = build3(**kw)
    print(f"{name:40s} partie prévisible {pred(x):.3f} | Spearman avec s09 {pd.Series(x).corr(pd.Series(s09), method='spearman'):.3f}")

# --- round 4: more weight on our French original-text measure
def build4(wfr=2.0):
    m, n = v_org.copy(), n_org.copy()
    vo, no = df["own_V_p"].to_numpy(float), wfr * df["own_n_p"].to_numpy(float)
    ok = fr & np.isfinite(vo) & (no > 0)
    m[ok] = (n_org[ok] * v_org[ok] + no[ok] * vo[ok]) / (n_org[ok] + no[ok]); n[ok] = n_org[ok] + no[ok]
    mu = np.nanmean(m); s = (n * m + 11 * mu) / (n + 11); s = s + 0.5 * inten * (s - mu)
    return zs(s) + 0.75 * gl
for wfr in (2.0, 3.0):
    x = build4(wfr)
    print(f"J  poids français ×{wfr:.0f}                        partie prévisible {pred(x):.3f} | Spearman avec s09 {pd.Series(x).corr(pd.Series(s09), method='spearman'):.3f}")

# --- round 5: NLTK (VADER as a second English instrument, Snowball stemming for French coverage)
import time
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from hk.nrc import COURTESY, PROCEDURE
t0 = time.time()
va, va_f = SentimentIntensityAnalyzer(), SentimentIntensityAnalyzer()
for w_ in list(va_f.lexicon):
    if w_ in COURTESY or w_ in PROCEDURE or w_ in {"thank", "thanks", "kind", "kindly", "grateful", "pleased", "welcome", "congratulate"}:
        del va_f.lexicon[w_]
en_idx = np.flatnonzero(~fr)
vad = np.full(len(df), np.nan); vad_f = np.full(len(df), np.nan)
for i in en_idx:
    vad[i] = va.polarity_scores(txt[i] or "")["compound"]; vad_f[i] = va_f.polarity_scores(txt[i] or "")["compound"]
print(f"\nVADER calculé sur {len(en_idx)} discours anglais en {time.time()-t0:.0f}s | corr VADER vs nrc_V_mean (EN) {np.corrcoef(vad[en_idx], v_org[en_idx])[0,1]:.3f}")

def with_vader(base_s, v, beta=0.5):
    """Blend a second English instrument into the shrunk score, keeping the English block's mean/std."""
    s = base_s.copy(); e = en_idx
    vz = (v[e] - np.nanmean(v[e])) / np.nanstd(v[e])
    se = s[e]; mu_e, sd_e = se.mean(), se.std()
    new = (se - mu_e) / sd_e + beta * vz
    s[e] = (new - new.mean()) / new.std() * sd_e + mu_e
    return s

def shrunk(en_filter=False):
    m, n = v_org.copy(), n_org.copy()
    vo, no = df["own_V_p"].to_numpy(float), df["own_n_p"].to_numpy(float)
    ok = fr & np.isfinite(vo) & (no > 0)
    m[ok] = (n_org[ok] * v_org[ok] + no[ok] * vo[ok]) / (n_org[ok] + no[ok]); n[ok] = n_org[ok] + no[ok]
    if en_filter:
        vf, nf = df["own_V_f"].to_numpy(float), df["own_n_f"].to_numpy(float)
        ok = ~fr & np.isfinite(vf) & (nf > 0); m[ok], n[ok] = vf[ok], nf[ok]
    mu = np.nanmean(m); s = (n * m + 11 * mu) / (n + 11); return s + 0.5 * inten * (s - mu)

final = lambda s: zs(s) + 0.75 * gl
for name, x in (("K  s09 + VADER (anglais)", final(with_vader(shrunk(), vad))),
                ("L  C + VADER sans politesse", final(with_vader(shrunk(True), vad_f))),
                ("M  C seul (rappel)", final(shrunk(True))),
                ("N  s09 + VADER sans politesse", final(with_vader(shrunk(), vad_f)))):
    print(f"{name:32s} partie prévisible {pred(x):.3f} | Spearman avec s09 {pd.Series(x).corr(pd.Series(s09), method='spearman'):.3f}")

# Snowball stemming: French coverage of our original-text measure
from nltk.stem.snowball import FrenchStemmer
from hk.nrc import lexicons, TOKEN
st_ = FrenchStemmer(); _, _, fr_uni = lexicons()
stem_lex = pd.Series(fr_uni).groupby(lambda w: st_.stem(w)).mean().to_dict()
fr_idx = np.flatnonzero(fr)[:20000]
cov_old = [sum(1 for t in TOKEN.findall(str(txt[i]).lower()) if t in fr_uni) for i in fr_idx]
cov_new = [sum(1 for t in TOKEN.findall(str(txt[i]).lower()) if st_.stem(t.split("'")[-1]) in stem_lex) for i in fr_idx]
print(f"Français, mots reconnus par discours : exact {np.median(cov_old):.0f} (moyenne {np.mean(cov_old):.1f}) -> racines Snowball {np.median(cov_new):.0f} (moyenne {np.mean(cov_new):.1f})")

# --- round 6: French original-text measure with Snowball stems
from hk import nrc
r = [nrc.speech_scores(txt[i] or "", "fr", skip_courtesy=False, fr_stem=True) if fr[i] else (np.nan, 0) for i in range(len(df))]
vs_ = np.array([a for a, _ in r], float); ns_ = np.array([b for _, b in r], float)
print(f"\nFR racines : mots reconnus médiane {np.median(ns_[fr]):.0f} | corr avec la mesure des organisateurs {np.corrcoef(vs_[fr & np.isfinite(vs_)], v_org[fr & np.isfinite(vs_)])[0,1]:.3f} (avant : 0,66)")
def shrunk_stem(en_filter=False, wfr=1.0):
    m, n = v_org.copy(), n_org.copy()
    ok = fr & np.isfinite(vs_) & (ns_ > 0); no = wfr * ns_
    m[ok] = (n_org[ok] * v_org[ok] + no[ok] * vs_[ok]) / (n_org[ok] + no[ok]); n[ok] = n_org[ok] + no[ok]
    if en_filter:
        vf, nf = df["own_V_f"].to_numpy(float), df["own_n_f"].to_numpy(float)
        ok = ~fr & np.isfinite(vf) & (nf > 0); m[ok], n[ok] = vf[ok], nf[ok]
    mu = np.nanmean(m); s = (n * m + 11 * mu) / (n + 11); return s + 0.5 * inten * (s - mu)
for name, x in (("O  s09 avec FR par racines", final(shrunk_stem())),
                ("P  O + C + VADER sans politesse", final(with_vader(shrunk_stem(True), vad_f)))):
    sp_fr = pd.Series(x[fr]).corr(pd.Series(s09[fr]), method="spearman")
    print(f"{name:34s} partie prévisible {pred(x):.3f} | Spearman avec s09 {pd.Series(x).corr(pd.Series(s09), method='spearman'):.3f} (FR {sp_fr:.3f})")
