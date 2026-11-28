"""Signaux d'arousal / valence sans cible : cohérence inter-familles, comportement attendu, recettes.

Etapes (python eda/arousal_signals.py [proxy|analysis|all]) :
  proxy    : entraine un modèle GloVe -> lexique NRC (A et V) sur le TRAIN (cible = colonne nrc_*_mean, pas de y),
             sauvegarde artifacts/preprocess/glove_proxy_{A,V}.joblib et les prédictions test.
  analysis : corrélations intra-source, ACP par source, effets de comportement, recettes, figures, tables.
Aucun fichier existant n'est modifié.
"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
SCR = Path("/tmp/claude-1000/-home-antoine-dev-Hickathon2026/f473bed3-ebc0-4f9c-b6d5-696ca8615d48/scratchpad")
FIG = ROOT / "artifacts" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
GL = [f"glove_mean_{i:02d}" for i in range(50)]
SRC = ["assemblee", "senat", "uk_commons", "us_congress"]


def load_test():
    from hk import config as C
    from hk.data import _prepared
    df = _prepared(C.TEST_FILE)
    df["nw"] = np.expm1(df["log_n_words"])
    return df


def stage_proxy():
    import joblib, lightgbm as lgb
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    cols = GL + ["nrc_A_mean", "nrc_V_mean", "nrc_hit_count_log", "log_n_words", "source"]
    tr = pd.read_parquet(ROOT / "data/parquet/x_train_final.parquet", columns=cols)
    te = pd.read_parquet(ROOT / "data/parquet/x_test_final.parquet", columns=cols + ["id"])
    tr = tr[np.expm1(tr.nrc_hit_count_log) >= 5]
    sub = tr.sample(400_000, random_state=0)
    out = pd.DataFrame({"id": te["id"].to_numpy()})
    mask_te = np.expm1(te.nrc_hit_count_log) >= 5
    for ax in "AV":
        y = f"nrc_{ax}_mean"
        rg = Ridge(alpha=1.0).fit(sub[GL], sub[y])
        gb = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.08, num_leaves=63, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
        gb.fit(sub[GL], sub[y])
        p_r, p_g = rg.predict(te[GL]), gb.predict(te[GL])
        print(ax, "R2 test (n_hits>=5)  ridge %.3f  lgbm %.3f" % (
            r2_score(te.loc[mask_te, y], p_r[mask_te]), r2_score(te.loc[mask_te, y], p_g[mask_te])), flush=True)
        joblib.dump(gb, ROOT / "artifacts/preprocess" / f"glove_proxy_{ax}.joblib")
        out[f"glove_{ax}"] = p_g
    out.to_parquet(SCR / "glove_proxy_test.parquet")


# ----------------------------------------------------------------------------- recettes
def shr(x, n, k, prior):
    """Rétrécissement bayésien vers un a priori : (n*x + k*prior) / (n + k), n = nb de mots reconnus par NRC."""
    return (n * np.asarray(x, "f8") + k * prior) / (n + k)


def prior_from(v, g, n):
    """Prior linéaire v ~ a + b*g (ajusté sur les textes avec >= 5 mots reconnus) : l'a priori sémantique GloVe, à l'échelle de v."""
    v = np.asarray(v, "f8"); m = (n >= 5) & np.isfinite(v)
    b, a = np.polyfit(g[m], v[m], 1)
    return a + b * g


def zs(x, ref=None):
    x = np.asarray(x, "f8"); r = x if ref is None else ref
    return (x - np.nanmean(r)) / max(np.nanstd(r), 1e-12)


def zw(x):
    """z-score robuste pour densités rares : winsorisation au 99,5e centile."""
    x = np.asarray(x, "f8"); x = np.minimum(x, np.nanpercentile(x, 99.5)); return zs(x)


RHET = ["native_exclamation_sentence_fraction", "en_exclamation_sentence_fraction", "repeated_punctuation_density",
        "en_confrontation_density", "en_intensifier_density", "en_emphasis_density", "en_negative_frame_density",
        "native_negative_frame_density", "en_certainty_density", "native_certainty_density"]
CALM = ["en_thanks_density", "en_polite_address_density", "en_hedging_density", "en_downtoner_density",
        "native_uncertainty_density"]
FRAMES_POS = ["en_positive_frame_density", "native_positive_frame_density", "en_thanks_density", "en_cooperation_density"]
FRAMES_NEG = ["en_negative_frame_density", "native_negative_frame_density", "en_confrontation_density"]


def block(df, cols):
    return np.mean([zw(df[c]) for c in cols], axis=0)


def recipes_A(df, gl):
    n = np.expm1(df["nrc_hit_count_log"].to_numpy("f8")); k = 30
    mu = lambda c: np.nanmean(df[c])
    net = df["nrc_A_fraction_above_060"] - df["nrc_A_fraction_below_040"]
    parts = {"nrc_A_mean": df["nrc_A_mean"], "nrc_A_median": df["nrc_A_median"], "nrc_A_q90": df["nrc_A_q90"],
             "net_share": net, "ctx_high_arousal_fraction": df["ctx_high_arousal_fraction"]}
    ga = gl["glove_A"].to_numpy("f8")
    a1 = np.mean([zs(shr(v, n, k, np.nanmean(v))) for v in parts.values()], axis=0)
    a2 = np.mean([zs(shr(v, n, k, prior_from(v, ga, n))) for v in parts.values()], axis=0)
    rh, ca = block(df, RHET), block(df, CALM + [])
    a3 = zs(a2) + 0.3 * (zs(rh) - zs(ca))
    hot = df["ctx_negative_high_arousal_fraction"] + df["ctx_positive_high_arousal_fraction"]
    a4 = zs(shr(hot, n, k, np.nanmean(hot)))
    a5 = zs(a2) + 0.3 * zs(df["is_procedural"].to_numpy("f8") * -1)  # pénalité formules procédurales
    return {"A1_lex_consensus": a1, "A2_lex_glove_prior": a2, "A3_heat": a3, "A4_hot_words": a4, "A5_procedural_penalty": a5}


def recipes_V(df, gl):
    n = np.expm1(df["nrc_hit_count_log"].to_numpy("f8")); k = 30
    neg = df["nrc_V_mean"] - 2 * df["ctx_negation_scope_hit_fraction"] * (df["ctx_negation_scope_valence_mean"] - 0.5)
    parts = {"V_negcorr": neg, "V_median": df["nrc_V_median"], "V_qmid": (df["nrc_V_q10"] + df["nrc_V_q90"]) / 2,
             "net_share": df["nrc_V_fraction_above_060"] - df["nrc_V_fraction_below_040"],
             "extreme": df["ctx_extreme_positive_fraction"] - df["ctx_extreme_negative_fraction"]}
    gv = gl["glove_V"].to_numpy("f8")
    v1 = np.mean([zs(shr(v, n, k, np.nanmean(v))) for v in parts.values()], axis=0)
    v2 = np.mean([zs(shr(v, n, k, prior_from(v, gv, n))) for v in parts.values()], axis=0)
    fr = block(df, FRAMES_POS) - block(df, FRAMES_NEG)
    v3 = zs(v2) + 0.3 * zs(fr)
    return {"V1_lex_consensus": v1, "V2_lex_glove_prior": v2, "V3_frames": v3}


def cohen_d(a, b):
    a, b = np.asarray(a, "f8"), np.asarray(b, "f8")
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    d = (a.mean() - b.mean()) / sp
    se = np.sqrt((len(a) + len(b)) / (len(a) * len(b)) + d * d / (2 * (len(a) + len(b))))
    return d, 1.96 * se


def stage_analysis():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = load_test()
    gl = pd.read_parquet(SCR / "glove_proxy_test.parquet")
    assert (gl["id"].to_numpy() == df["id"].to_numpy()).all()
    df["glove_A"] = gl["glove_A"].to_numpy(); df["glove_V"] = gl["glove_V"].to_numpy()
    RA, RV = recipes_A(df, gl), recipes_V(df, gl)
    for k, v in {**RA, **RV}.items(): df[k] = v
    n = np.expm1(df.nrc_hit_count_log)
    df["net_A"] = df.nrc_A_fraction_above_060 - df.nrc_A_fraction_below_040
    df["rhet"] = block(df, RHET); df["calm"] = block(df, CALM)
    L = []
    P = lambda *a: (print(*a), L.append(" ".join(str(x) for x in a)))
    sp = lambda a, b: pd.Series(a).rank().corr(pd.Series(b).rank())

    # ---- 1. cohérence inter-méthodes, intra-source, textes >= 30 mots
    LEX = ["nrc_A_mean", "nrc_A_median", "nrc_A_q90", "net_A", "ctx_high_arousal_fraction", "ctx_arousal_mean_positive"]
    feats = LEX + ["glove_A"] + RHET + CALM + ["nrc_D_mean", "nrc_A_std", "is_procedural", "log_n_words"]
    P("## 1. Spearman intra-source (textes >= 30 mots) avec le consensus lexical A1 et avec le prior GloVe")
    rows = {}
    for src in SRC:
        d = df[(df.source == src) & (df.nw >= 30)]
        r = d[feats + ["A1_lex_consensus"]].rank()
        rows[src] = r.corr()
    tab = pd.DataFrame({f"{s[:3]}_vsA1": rows[s]["A1_lex_consensus"] for s in SRC}).drop("A1_lex_consensus")
    tab2 = pd.DataFrame({f"{s[:3]}_vsGloVe": rows[s]["glove_A"] for s in SRC}).drop("glove_A")
    t = pd.concat([tab, tab2], axis=1).round(2)
    P(t.to_string()); P()
    # cohérence interne du bloc rhétorique (FR : seules langues où '!' existe)
    for nm, cols in [("RHET", RHET), ("CALM", CALM)]:
        for grp, srcs in [("FR", ["assemblee", "senat"]), ("EN", ["uk_commons", "us_congress"])]:
            d = df[df.source.isin(srcs) & (df.nw >= 30)]
            cc = [c for c in cols if d[c].nunique() > 2 and np.nanpercentile(d[c], 99.5) > 0]  # '!' n'existe pas en EN
            Z = pd.DataFrame({c: zw(d[c]) for c in cc}); C = Z.corr().to_numpy()
            m = C[np.triu_indices(len(cc), 1)].mean(); kk = len(cc)
            P(f"cohérence {nm} {grp}: r inter-items moyen {m:.3f}, alpha de Cronbach {kk*m/(1+(kk-1)*m):.2f}")
    # ---- 2. ACP par source
    from sklearn.decomposition import PCA
    blk = LEX + ["glove_A"] + RHET + CALM
    P(); P("## 2. ACP par source (rangs, textes >= 30 mots) : variance PC1, PC2 et congruence des chargements")
    load = {}
    for src in SRC:
        d = df[(df.source == src) & (df.nw >= 30)]
        Z = d[blk].rank(pct=True); Z = (Z - Z.mean()) / Z.std()
        p = PCA(3).fit(Z); load[src] = pd.DataFrame(p.components_.T, index=blk, columns=["PC1", "PC2", "PC3"])
        P(src, "var expliquée", p.explained_variance_ratio_.round(3).tolist())
    lex_glove = LEX + ["glove_A"]
    def tucker(a, b): return abs((a * b).sum()) / np.sqrt((a * a).sum() * (b * b).sum())
    ref = load["uk_commons"]["PC1"]
    for src in SRC: P(src, "PC1 congruence (Tucker) avec uk_commons, sur tout le bloc:", round(tucker(load[src]["PC1"], ref), 2),
                      "| sur lexique+GloVe seul:", round(tucker(load[src].loc[lex_glove, "PC1"], ref[lex_glove]), 2))
    # chargements PC lexique+glove+rhét pour figure
    fig, ax = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    im = ax[0].imshow(pd.concat([load[s]["PC1"] for s in SRC], axis=1).to_numpy(), cmap="coolwarm", vmin=-.5, vmax=.5)
    ax[0].set_yticks(range(len(blk))); ax[0].set_yticklabels(blk, fontsize=7); ax[0].set_xticks(range(4)); ax[0].set_xticklabels([s[:6] for s in SRC])
    ax[0].set_title("Chargements PC1 par source (bloc d'activation)"); plt.colorbar(im, ax=ax[0], shrink=.6)
    Ct = df[(df.nw >= 30)][LEX + ["glove_A", "rhet", "calm", "nrc_D_mean", "is_procedural"]].rank().corr()
    im2 = ax[1].imshow(Ct.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax[1].set_xticks(range(len(Ct))); ax[1].set_xticklabels(Ct.columns, rotation=90, fontsize=7); ax[1].set_yticks(range(len(Ct))); ax[1].set_yticklabels(Ct.columns, fontsize=7)
    ax[1].set_title("Spearman (>=30 mots) : lexique B/H, GloVe, rhétorique, calme"); plt.colorbar(im2, ax=ax[1], shrink=.6)
    fig.savefig(FIG / "arousal_coherence_pca_loadings.png", dpi=110); plt.close(fig)

    # ---- 3. comportement attendu
    P(); P("## 3. Comportement attendu (d de Cohen [IC95%]) ; procédural vs non, textes <= 15 mots")
    sc = ["nrc_A_mean", "A1_lex_consensus", "A2_lex_glove_prior", "A3_heat", "A4_hot_words", "glove_A", "rhet", "calm"]
    out = {}
    for src in SRC:
        d = df[(df.source == src) & (df.nw <= 15)]
        a, b = d[d.is_procedural == 1], d[d.is_procedural == 0]
        out[src] = {c: "%.2f±%.2f" % cohen_d(a[c], b[c]) for c in sc}
    P(pd.DataFrame(out).to_string()); P("(n procédural: " + ", ".join(f"{s[:3]}={int(((df.source==s)&(df.nw<=15)&(df.is_procedural==1)).sum())}" for s in SRC) + ")")
    P("part de textes sans mot NRC (n=0):", round(float((n == 0).mean()), 3), "| n<5:", round(float((n < 5).mean()), 3),
      "| nrc_A_mean moyen si n<5:", round(float(df.nrc_A_mean[n < 5].mean()), 3), "| part de exactement 0.5:", round(float((df.nrc_A_mean == 0.5).mean()), 3))
    P(); P("## 3b. Exclamation présente vs absente (assemblee+senat), par tranche de longueur")
    fr = df[df.source.isin(["assemblee", "senat"])].copy()
    fr["tr"] = pd.cut(fr.nw, [0, 10, 20, 40, 500])
    res = {}
    for tr, d in fr.groupby("tr", observed=True):
        a, b = d[d.exclamation_present == 1], d[d.exclamation_present == 0]
        res[str(tr)] = {c: "%.2f±%.2f" % cohen_d(a[c], b[c]) for c in ["nrc_A_mean", "A1_lex_consensus", "glove_A", "ctx_high_arousal_fraction", "rhet"]}
    P(pd.DataFrame(res).to_string())
    P("taux exclamation_present par source:", df.groupby("source").exclamation_present.mean().round(3).to_dict())
    P("corr native vs en exclamation_sentence_fraction (FR):", round(sp(fr.native_exclamation_sentence_fraction, fr.en_exclamation_sentence_fraction), 2))
    # ---- 3c. langues
    P(); P("## 3c. FR traduit vs EN natif (textes >= 30 mots) : moyenne (écart-type)")
    g = df[df.nw >= 30].groupby("source")[["nrc_word_coverage", "nrc_A_mean", "glove_A", "nrc_V_mean", "glove_V", "ctx_high_arousal_fraction"]].agg(["mean", "std"]).round(3)
    P(g.to_string())
    P("corr(A1, glove_A) par source:", {s[:3]: round(sp(df[(df.source == s) & (df.nw >= 30)].A1_lex_consensus, df[(df.source == s) & (df.nw >= 30)].glove_A), 2) for s in SRC})

    # ---- 4. recettes
    P(); P("## 4a. Spearman entre recettes d'arousal (test complet, 372 812 lignes) et biais de longueur")
    names = ["nrc_A_mean"] + list(RA)
    M = df[names + ["glove_A"]].rank().corr().round(2); P(M.to_string())
    P("Spearman avec log_n_words :", {k: round(sp(df[k], df.log_n_words), 2) for k in names})
    P("Spearman avec nrc_word_coverage :", {k: round(sp(df[k], df.nrc_word_coverage), 2) for k in names})
    P("moyenne par source (z) :"); P(df.groupby("source")[list(RA)].mean().round(2).to_string())
    P(); P("## 4b. Spearman entre recettes de valence")
    vn = ["nrc_V_mean"] + list(RV)
    P(df[vn + ["glove_V"]].rank().corr().round(2).to_string())
    P("Spearman avec log_n_words :", {k: round(sp(df[k], df.log_n_words), 2) for k in vn})
    # cohérence valence inter-méthodes
    fr_v = FRAMES_POS + FRAMES_NEG
    d = df[df.nw >= 30]
    P("valence, Spearman (>=30 mots) avec V1 :", {c: round(sp(d[c], d.V1_lex_consensus), 2) for c in fr_v + ["glove_V"]})
    # figures recettes
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for a_, nm, m in [(ax[0], "arousal", M), (ax[1], "valence", df[vn + ["glove_V"]].rank().corr())]:
        im = a_.imshow(m.to_numpy(), cmap="viridis", vmin=0, vmax=1); a_.set_xticks(range(len(m))); a_.set_xticklabels(m.columns, rotation=60, ha="right", fontsize=8)
        a_.set_yticks(range(len(m))); a_.set_yticklabels(m.columns, fontsize=8); a_.set_title(f"Spearman entre recettes ({nm})")
        for i in range(len(m)):
            for j in range(len(m)): a_.text(j, i, f"{m.to_numpy()[i,j]:.2f}", ha="center", va="center", fontsize=7, color="w")
    fig.savefig(FIG / "arousal_valence_recipes_spearman.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for src in SRC:
        d = df[df.source == src]
        ax[0].plot(*zip(*[(b, d[d.nw.between(lo, hi)]["A2_lex_glove_prior"].mean()) for b, (lo, hi) in enumerate([(0,5),(5,10),(10,20),(20,40),(40,80),(80,160),(160,500)])]), label=src, marker="o")
    ax[0].set_xticks(range(7)); ax[0].set_xticklabels(["<5","5-10","10-20","20-40","40-80","80-160",">160"]); ax[0].set_xlabel("nb de mots"); ax[0].set_ylabel("A2 (z)"); ax[0].legend(); ax[0].set_title("Recette A2 selon la longueur")
    d = df[(df.nw <= 15)]
    pr = pd.DataFrame({s: [d[(d.source == s) & (d.is_procedural == k)]["A2_lex_glove_prior"].mean() for k in (0, 1)] for s in SRC}, index=["non procédural", "procédural"])
    pr.T.plot.bar(ax=ax[1], rot=0); ax[1].set_title("A2 (z), textes <= 15 mots : procédural vs autres")
    fig.savefig(FIG / "arousal_recipe_A2_length_procedural.png", dpi=110); plt.close(fig)
    (SCR / "analysis_out.txt").write_text("\n".join(L))
    df[["id"] + list(RA) + list(RV)].to_parquet(SCR / "recipes_test.parquet")


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    if st in ("proxy", "all"): stage_proxy()
    if st in ("analysis", "all"): stage_analysis()
