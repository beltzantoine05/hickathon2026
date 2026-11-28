"""Arousal: our own NRC v2 arousal (teammate's valence method transposed). Label-free, test features only.
English: v2 unigrams + 2-word expressions on clean_text; French: v1 FR->EN translation table mapped to v2 arousal,
looked up on the NATIVE text with Snowball stems. Courtesy/procedure words skipped (variant _f). No negation flip
(negation does not invert arousal). Also per-sentence max intensity. Cache: OUT parquet.
Run: PYTHONPATH=. .venv/bin/python eda/arousal_own_nrc.py [cache.parquet]   then   ... analyse <cache.parquet>"""
import sys, numpy as np, pandas as pd
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from hk import config as C, nrc
from hk.data import _prepared
from hk.preprocess import attach_text

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "analyse" else C.ROOT / "artifacts" / "cache" / "arousal_own_nrc.parquet"
SENT_END = set(".!?;")

@lru_cache(maxsize=1)
def lex_a():
    v2 = pd.read_csv(nrc.V2_FILE, sep="\t", keep_default_na=False)
    v2["term"] = v2["term"].str.lower(); v2["a"] = (v2["arousal"] + 1) / 2
    sp = v2.term.str.contains(" ")
    uni = dict(zip(v2.term[~sp], v2.a[~sp])); mwe = dict(zip(v2.term[sp], v2.a[sp]))
    fr = pd.read_csv(nrc.FR_FILE, sep="\t", keep_default_na=False)
    fr["ew"], fr["fw"] = fr["English Word"].str.lower(), fr["French Word"].str.lower().str.strip()
    fr = fr[fr.ew.isin(uni) & ~fr.fw.str.contains(" ") & (fr.fw != "")]
    fr_uni = fr.assign(a=fr.ew.map(uni)).groupby("fw")["a"].mean().to_dict()
    from nltk.stem.snowball import FrenchStemmer
    st = FrenchStemmer()
    by_stem = pd.Series(fr_uni).groupby(lambda w: st.stem(w)).mean().to_dict()
    return uni, mwe, fr_uni, by_stem, st

def one(args):
    text, fr = args
    uni, mwe, fr_uni, by_stem, st = lex_a()
    toks = nrc.TOKEN.findall(str(text).lower())
    allv, filt, sent, smax, i = [], [], [], [], 0
    while i < len(toks):
        t = toks[i]
        if t in nrc.CLAUSE_END:
            if t in SENT_END and sent: smax.append(np.mean(sent)); sent = []
            i += 1; continue
        v, step, polite = None, 1, (t in nrc.COURTESY or t in nrc.PROCEDURE)
        if not fr and i + 1 < len(toks) and f"{t} {toks[i+1]}" in mwe:
            v, step, polite = mwe[f"{t} {toks[i+1]}"], 2, False
        elif not fr:
            v = uni.get(t.replace("'s", ""))
        else:
            w = t.split("'")[-1]; v = fr_uni.get(w)
            if v is None: v = by_stem.get(st.stem(w))
        if v is not None:
            allv.append(v)
            if not polite: filt.append(v); sent.append(v)
        i += step
    if sent: smax.append(np.mean(sent))
    m = lambda x: float(np.mean(x)) if x else np.nan
    return m(allv), len(allv), m(filt), len(filt), (max(smax) if smax else np.nan)

if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "analyse"):
    df = attach_text(_prepared(C.TEST_FILE)[["id", "source"]].copy(), C.TEST_FILE)
    fr = df.source.isin(["assemblee", "senat"]).to_numpy()
    with Pool(8) as p:
        res = p.map(one, zip(df.clean_text.fillna("").to_numpy(), fr), chunksize=2000)
    out = pd.DataFrame(res, columns=["ownA_p", "ownA_np", "ownA_f", "ownA_nf", "ownA_smax"])
    out["id"] = df["id"].to_numpy(); OUT.parent.mkdir(parents=True, exist_ok=True); out.to_parquet(OUT)
    print(out.describe().T.round(3).to_string())


# ------------------------------------------------------------------ analysis (run: ... analyse <cache.parquet>)
def analyse(cache):
    import json
    from scipy.stats import spearmanr
    from hk.unsup import RECIPES, rescale
    from hk import arousal_composite as AC, arousal_dom as AD
    df = _prepared(C.TEST_FILE); R = RECIPES["arousal"]
    own = pd.read_parquet(cache).set_index("id").reindex(df["id"]).reset_index(drop=True)
    src = df["source"].astype(str).to_numpy()
    def wz(x):  # within-chamber z, NaN -> 0, clip 4
        x = pd.Series(np.asarray(x, float)); g = x.groupby(src)
        z = ((x - g.transform("mean")) / g.transform("std")).fillna(0).clip(-4, 4).to_numpy(); return (z - z.mean()) / z.std()
    def shrink(m, n, k=20.0):
        m = pd.Series(m); mu = m.groupby(src).transform("mean"); m = m.fillna(mu)
        return ((n * m + k * mu) / (n + k)).to_numpy()
    sa = AC.load(); comps = AC._components(AC._raw_parts(df, sa["glob_mean"], sa["src_stats"]), sa["z"])
    zc = {k: AC._z(comps[k], *sa["zc"][k]) for k in AC.COMPONENTS}
    raw = {"nrc": R["nrc_raw"](df), "lexg": R["lex_glove"](df), "eb": R["eb_mom"](df), "comp": R["composite"](df),
           "s09": R["composite_delex"](df), "s10": R["delex_hot"](df)}
    st6 = AD.load(); z6 = AC._z(AD._z6_raw(df, st6), *st6["z6"]); raw["compdom"] = (5 * raw["comp"] + z6) / 6
    oA = wz(shrink(own.ownA_f.to_numpy(), own.ownA_nf.to_numpy())); oAp = wz(shrink(own.ownA_p.to_numpy(), own.ownA_np.to_numpy()))
    smax = wz(own.ownA_smax.to_numpy()); brev = wz(-df["log_n_words"].to_numpy(float))
    print("Spearman ownA_f(raw) / ownA_f(shrunk wz) vs:")
    for k, v in [("nrc_A_mean", raw["nrc"]), ("eb_A", raw["eb"]), ("lex comp", zc["lex"]), ("composite", raw["comp"]), ("s09", raw["s09"]), ("s10", raw["s10"]), ("ownA_p", oAp), ("brevity", brev), ("smax", smax)]:
        print(f"  {k:10s} {spearmanr(own.ownA_f, v, nan_policy='omit')[0]:+.3f}  {spearmanr(oA, v)[0]:+.3f}")
    for lang, msk in [("EN", ~np.isin(src, ["assemblee", "senat"])), ("FR", np.isin(src, ["assemblee", "senat"]))]:
        print(f"  {lang}: rho(ownA_f, nrc_A_mean)={spearmanr(own.ownA_f[msk], raw['nrc'][msk], nan_policy='omit')[0]:.3f}  rho(ownA_f,s09)={spearmanr(oA[msk], raw['s09'][msk])[0]:.3f}")
    print("ownA_f raw mean by chamber:", own.ownA_f.groupby(src).mean().round(3).to_dict(), " n words matched:", own.ownA_nf.groupby(src).median().to_dict())
    # ---- 7 uploads
    def sub(x, m=None, s=None):
        x = np.where(np.isnan(x), np.nanmean(x), x); return rescale(x, m, s, float(np.mean(x)), float(np.std(x)))
    S = {"s01": (sub(raw["nrc"]), .13), "s02": (sub(raw["lexg"], .50, .02), .12), "s03": (sub(raw["eb"], .545, .027), .09),
         "s05": (sub(raw["comp"], .50, .055), .40), "s08": (sub(raw["compdom"], .50, .055), .35),
         "s09": (sub(raw["s09"], .50, .055), .43), "s10": (sub(raw["s10"], .50, .055), .44)}
    P = np.stack([v[0] for v in S.values()]); lb = np.array([v[1] for v in S.values()]); mu, sd = P.mean(1), P.std(1)
    Z = (P - mu[:, None]) / sd[:, None]; Cm = Z @ Z.T / Z.shape[1]
    def implied(m, s, l): return l * (s**2 + sd**2 + (m - mu)**2) / (2 * s * sd)
    def ccc(rho, m, s, pm=.50, ps=.055): return 2 * rho * s * ps / (s**2 + ps**2 + (m - pm)**2)
    rng = np.random.default_rng(0); Ci = np.linalg.pinv(Cm); F = []
    for m in np.arange(.40, .66, .005):
        for s in np.arange(.01, .151, .0025):
            ok = sum(1 for _ in range(30) if (lambda r: np.all(np.abs(r) <= 1) and r @ Ci @ r <= 1)(implied(m, s, lb + rng.uniform(-.005, .005, 7))))
            if ok: F.append((m, s, ok / 30))
    F = np.array(F); print(f"feasible scale points {len(F)}: m {F[:,0].min():.3f}-{F[:,0].max():.3f}, s {F[:,1].min():.3f}-{F[:,1].max():.3f}")
    # candidates (standardised): project on span of the 7 uploads -> known part + residual
    zs = lambda v: (v - v.mean()) / v.std()
    z09 = zs(raw["s09"]); comp_own = np.mean([zc[k] for k in AC.COMPONENTS if k != "lex"] + [oA], axis=0)
    cand = {"s09": z09, "a_comp_lex->ownA(no delex)": zs(comp_own),
            "a2_s09-0.25ownA": zs(raw["s09"] / raw["s09"].std() - .25 * oA), "b_s09+0.3ownA": zs(raw["s09"] / raw["s09"].std() + .3 * oA),
            "b_s09-0.3ownA": zs(raw["s09"] / raw["s09"].std() - .3 * oA), "c_s09+0.3brev": zs(raw["s09"] / raw["s09"].std() + .3 * brev),
            "c_s09-0.3brev": zs(raw["s09"] / raw["s09"].std() - .3 * brev), "c_s09+0.3smax": zs(raw["s09"] / raw["s09"].std() + .3 * smax)}
    print("cand: spearman vs s09 | R2 on upload span | span-implied rho_known (median [p10,p90]) -> CCC if resid corr 0 | CCC s09 | r_resid needed for +0.03")
    base_ccc = None
    for k, x in cand.items():
        b, *_ = np.linalg.lstsq(Z.T, x, rcond=None); fit_ = Z.T @ b; r2 = 1 - np.var(x - fit_); res_sd = np.sqrt(max(1 - r2, 0))
        bs = np.linalg.lstsq(Z.T, z09, rcond=None)[0]
        kn, cc, c9, need = [], [], [], []
        for m, s, _ in F:
            for _ in range(5):
                r = implied(m, s, lb + rng.uniform(-.005, .005, 7)); rk = b @ r; r9 = bs @ r
                kn.append(rk); cc.append(ccc(rk, m, s)); c9.append(ccc(r9, m, s))
                # rho = rk + res_sd * r_e ; need ccc(rho) - ccc(r9) >= .03
                f = ccc(1, m, s); need.append(((r9 + .03 / f) - rk) / res_sd if res_sd > 1e-3 else np.nan)
        q = lambda a: f"{np.median(a):.3f} [{np.percentile(a,10):.3f},{np.percentile(a,90):.3f}]"
        print(f"  {k:28s} {spearmanr(x, z09)[0]:.3f} | R2 {r2:.3f} | {q(kn)} -> {q(cc)} | s09 {np.median(c9):.3f} | need r_e {np.nanmedian(need):+.2f}")
    print("chamber means at (0.50, 0.055):")
    for k in ["a_comp_lex->ownA(no delex)", "b_s09+0.3ownA", "b_s09-0.3ownA", "c_s09+0.3brev"]:
        y = .50 + .055 * cand[k]; print(f"  {k:28s}", pd.Series(y).groupby(src).mean().round(3).to_dict())

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "analyse":
    analyse(sys.argv[2])
