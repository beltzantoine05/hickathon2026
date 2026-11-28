"""EDA of families B (NRC VAD lexicon), F (native-language markers), G (English-translation markers), H (lexicon context).

Questions: what do these features measure, where are the fillers, what differs between chambers,
how faithful is the English translation (F vs G pairs), how redundant H is with B, and what it implies
for the unknown target (a chunk-weighted valence / arousal score).
Outputs: artifacts/reports/eda_B_F_G_H.md + figures in artifacts/figures/.
Run: python eda/family_B_F_G_H.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA, REP, FIG = ROOT / "data" / "parquet", ROOT / "artifacts" / "reports", ROOT / "artifacts" / "figures"
REP.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
COLORS = dict(zip(SOURCES, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
SEED, N = 42, 200_000
# Same concept measured on the original text (F) and on the English translation (G).
PAIRS = [("native_first_singular_density", "en_pronoun_i_density"), ("native_first_plural_density", "en_pronoun_we_density"),
         ("native_second_person_density", "en_pronoun_you_density"), ("native_third_person_density", "en_pronoun_they_density"),
         ("native_negations_density", "en_negation_density"), ("native_obligation_density", "en_obligation_density"),
         ("native_uncertainty_density", "en_hedging_density"), ("native_certainty_density", "en_certainty_density"),
         ("native_contrast_density", "en_contrast_density"), ("native_cause_density", "en_causal_density"),
         ("native_conditional_density", "en_conditional_density"), ("native_positive_frame_density", "en_positive_frame_density"),
         ("native_negative_frame_density", "en_negative_frame_density"), ("native_address_density", "en_polite_address_density"),
         ("native_question_sentence_fraction", "en_question_sentence_fraction"),
         ("native_exclamation_sentence_fraction", "en_exclamation_sentence_fraction"),
         ("native_word_bigram_repetition", "en_word_bigram_repetition")]


def family(f: str) -> list[str]:
    ws = openpyxl.load_workbook(ROOT / "dictionnaries/Features_dictionary_EN_FR.xlsx", read_only=True)["English"]
    return [r[1] for r in list(ws.iter_rows(values_only=True))[1:] if r[1] and r[2] == f]


def md(df: pd.DataFrame) -> str:
    return df.to_markdown()


def main() -> None:
    B, F, G, H = family("B"), family("F"), family("G"), family("H")
    df = pd.read_parquet(DATA / "x_test_final.parquet", columns=["source", "date"] + B + F + G + H + ["log_n_words"])
    tr = pd.read_parquet(DATA / "x_train_final.parquet", columns=["source", "date", "nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log"])
    s = df.sample(N, random_state=SEED)
    n_hits = np.expm1(df["nrc_hit_count_log"]).round()
    fr = df["source"].isin(["assemblee", "senat"])
    L = ["# EDA familles B, F, G, H (test, 372 812 lignes)", ""]

    # ---------- B: lexicon
    L += ["## B — lexique NRC VAD (sur la traduction anglaise)"]
    L += [f"- mots reconnus par discours (médiane) : " + ", ".join(f"{k} {v:.0f}" for k, v in n_hits.groupby(df.source).median().items())]
    L += [f"- 0 mot reconnu (valeurs de remplissage 0,5) : {(n_hits == 0).mean():.1%} ; < 5 mots : {(n_hits < 5).mean():.1%}"]
    L += [f"- couverture `nrc_word_coverage` médiane : " + ", ".join(f"{k} {v:.2f}" for k, v in df.groupby('source')['nrc_word_coverage'].median().items())]
    vad = df[["nrc_V_mean", "nrc_A_mean", "nrc_D_mean"]][n_hits >= 5].corr().round(2)
    L += ["- corrélations V/A/D (discours avec ≥ 5 mots) :", md(vad)]
    by_src = df[n_hits >= 5].groupby("source")[["nrc_V_mean", "nrc_A_mean", "nrc_D_mean", "nrc_V_std", "nrc_A_std"]].agg(["mean", "std"]).round(3)
    L += ["- par source (moyenne, écart-type entre discours) :", md(by_src)]
    # dispersion of the speech mean vs number of matched words (sampling noise of a mean of n words)
    bins = pd.cut(n_hits, [0, 2, 5, 10, 20, 50, 100, 1000], right=False)
    disp = df.groupby(bins, observed=True)[["nrc_V_mean", "nrc_A_mean"]].std().round(4)
    disp["part"] = (bins.value_counts(normalize=True).sort_index() * 100).round(1)
    L += ["- écart-type de la moyenne lexique selon le nombre de mots reconnus (bruit d'échantillonnage) :", md(disp)]

    # ---------- H: context
    L += ["", "## H — contexte émotionnel (dérivé du même lexique)"]
    Hc = [c for c in H if s[c].nunique() > 2]
    X = s[B].fillna(0.5)
    r2 = {}
    for c in Hc:
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 6)))
        r2[c] = cross_val_score(m, X, s[c], cv=3, scoring="r2").mean()
    r2 = pd.Series(r2).sort_values()
    L += ["- part de chaque variable H expliquée linéairement par les 32 variables B (R², 3 plis) — faible = information nouvelle :",
          md(r2.round(3).to_frame("R2_depuis_B").head(10)), "  (…) les plus redondantes :", md(r2.round(3).to_frame("R2_depuis_B").tail(5))]
    neg = df["ctx_negation_scope_hit_fraction"]
    L += [f"- mots du lexique dans la portée d'une négation : {neg.mean():.1%} en moyenne ; discours avec au moins un : {(neg > 0).mean():.1%}"]

    # ---------- F vs G: translation fidelity
    L += ["", "## F (langue d'origine) vs G (traduction anglaise) — même concept, deux textes"]
    rows = []
    for a, b in PAIRS:
        row = {"concept": a.replace("native_", "").replace("_density", "")}
        for src in SOURCES:
            m = s.source == src
            row[src] = s.loc[m, a].corr(s.loc[m, b], method="spearman")
        rows.append(row)
    fg = pd.DataFrame(rows).set_index("concept").round(2)
    L += ["Spearman entre la mesure native (F) et la mesure anglaise (G), par source :", md(fg)]
    L += [f"- médiane : FR {fg[['assemblee', 'senat']].stack().median():.2f}, EN {fg[['uk_commons', 'us_congress']].stack().median():.2f}"]
    plt.figure(figsize=(7.5, 6))
    plt.imshow(fg.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    plt.yticks(range(len(fg)), fg.index, fontsize=8); plt.xticks(range(4), fg.columns, rotation=30, ha="right", fontsize=9)
    for i in range(fg.shape[0]):
        for j in range(4):
            plt.text(j, i, f"{fg.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if fg.values[i, j] > 0.6 else "#191919")
    plt.colorbar(label="Spearman F vs G", shrink=0.7); plt.title("Fidélité de la traduction : texte d'origine vs anglais", fontsize=11)
    plt.tight_layout(); plt.savefig(FIG / "F_vs_G_translation.png", dpi=110); plt.close()

    # ---------- F and G: chamber profile and emotional relevance
    L += ["", "## F et G — profil par parlement (z-scores, variables les plus contrastées)"]
    FG = [c for c in F + G if s[c].nunique() > 2]
    z = (s[FG] - s[FG].mean()) / s[FG].std().replace(0, 1)
    prof = z.groupby(s.source).mean().T
    top = prof.abs().max(axis=1).sort_values(ascending=False).head(14).index
    L += [md(prof.loc[top].round(2))]
    L += ["", "## Lien avec le lexique (Spearman, discours avec ≥ 5 mots reconnus) — variables F/G les plus liées"]
    m5 = np.expm1(s["nrc_hit_count_log"]) >= 5
    corr = pd.DataFrame({t: s.loc[m5, FG].corrwith(s.loc[m5, t], method="spearman") for t in ["nrc_V_mean", "nrc_A_mean"]})
    for t in ["nrc_V_mean", "nrc_A_mean"]:
        o = corr[t].abs().sort_values(ascending=False).head(6).index
        L += [f"- {t} : " + ", ".join(f"{c} ({corr.loc[c, t]:+.2f})" for c in o)]

    # ---------- trends (train + test, by year)
    full = pd.concat([tr, df[["source", "date", "nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log"]]])
    full = full[np.expm1(full["nrc_hit_count_log"]) >= 5]
    yr = full["date"].astype(str).str[:4].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, t in zip(axes, ["nrc_V_mean", "nrc_A_mean"]):
        g = full.groupby([yr, "source"])[t].mean().unstack()
        for src in SOURCES:
            ax.plot(g.index, g[src], color=COLORS[src], lw=2, label=src)
        ax.set_title(f"{t} (discours ≥ 5 mots reconnus)", fontsize=10); ax.grid(alpha=0.15)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(FIG / "B_trends.png", dpi=110); plt.close(fig)

    (REP / "eda_B_F_G_H.md").write_text("\n".join(L))
    print("\n".join(l for l in L if not l.startswith("|")))


if __name__ == "__main__":
    main()
