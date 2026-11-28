"""EDA of feature families A (style/length/punctuation) and D (GloVe 50D means).

No training target yet: the lexicon means nrc_V_mean / nrc_A_mean (family B) serve as
proxy targets, because the official target is a chunk-weighted NRC VAD score.
Outputs: artifacts/reports/eda_A_D.md and figures in artifacts/figures/.
Run: python eda/family_A_D.py   (reads data/*.parquet produced by eda/to_parquet.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA, REP, FIG = ROOT / "data", ROOT / "artifacts" / "reports", ROOT / "artifacts" / "figures"
REP.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
COLORS = dict(zip(SOURCES, ["#257de0", "#f47230", "#00b894", "#f2a600"]))  # validated default categorical slots 1-4
PROXIES = ["nrc_V_mean", "nrc_A_mean"]
SEED, N_SAMPLE = 42, 200_000


def family_columns(fam: str) -> list[str]:
    """Columns of a family according to the official feature dictionary."""
    ws = openpyxl.load_workbook(ROOT / "dictionnaries/Features_dictionary_EN_FR.xlsx", read_only=True)["English"]
    return [r[1] for r in list(ws.iter_rows(values_only=True))[1:] if r[1] and r[2] == fam]


def describe(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per-feature summary: missing, distinct, zero share, quantiles, skew."""
    d = df[cols]
    out = pd.DataFrame({
        "nan%": d.isna().mean() * 100, "n_unique": d.nunique(), "zero%": (d == 0).mean() * 100,
        "min": d.min(), "p50": d.median(), "p99": d.quantile(0.99), "max": d.max(), "skew": d.skew(),
    })
    return out.round(3)


def source_profile(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean of each feature per source, in global standard deviations (z-scores)."""
    z = (df[cols] - df[cols].mean()) / df[cols].std().replace(0, 1)
    return z.groupby(df["source"]).mean().T.round(2)


def redundant_pairs(df: pd.DataFrame, cols: list[str], thr: float = 0.9) -> list[tuple]:
    """Feature pairs with |Spearman| above thr."""
    c = df[cols].rank().corr().abs()
    return [(a, b, round(c.loc[a, b], 3)) for i, a in enumerate(cols) for b in cols[i + 1:] if c.loc[a, b] > thr]


def proxy_corr(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Spearman correlation of each feature with the proxy targets, global and within source."""
    res = {}
    for p in PROXIES:
        res[f"{p}_all"] = df[cols].corrwith(df[p], method="spearman")
        within = [df[df.source == s][cols].corrwith(df[df.source == s][p], method="spearman") for s in SOURCES]
        res[f"{p}_within_mean"] = pd.concat(within, axis=1).mean(axis=1)
    return pd.DataFrame(res).round(3)


def ridge_r2(X: pd.DataFrame, y: pd.Series) -> float:
    """5-fold CV R2 of a standardized ridge: how much linear signal a feature block carries."""
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 6)))
    return float(cross_val_score(m, X.fillna(0), y, cv=5, scoring="r2").mean())


def plot_trends(df: pd.DataFrame, feats: list[str], name: str) -> None:
    """Yearly mean per source (small multiples, one panel per feature, single y-axis each)."""
    yr = df["date"].str[:4].astype(int)
    fig, axes = plt.subplots(2, (len(feats) + 1) // 2, figsize=(4.2 * ((len(feats) + 1) // 2), 6.5), squeeze=False)
    for ax, f in zip(axes.flat, feats):
        g = df.groupby([yr, "source"])[f].mean().unstack()
        for s in SOURCES:
            ax.plot(g.index, g[s], color=COLORS[s], lw=2, label=s)
        ax.set_title(f, fontsize=10, color="#191919")
        ax.grid(alpha=0.15)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in list(axes.flat)[len(feats):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Moyenne annuelle par source (train)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=110)
    plt.close(fig)


def plot_source_heatmap(prof: pd.DataFrame, name: str) -> None:
    """Diverging heatmap of per-source z-scores (blue <0, gray 0, orange >0)."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#f47230"])
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(prof) + 1.6))
    im = ax.imshow(prof.values, cmap=cmap, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(len(prof)), prof.index, fontsize=8)
    ax.set_xticks(range(prof.shape[1]), prof.columns, fontsize=9, rotation=30, ha="right")
    fig.colorbar(im, ax=ax, shrink=0.6, label="écart à la moyenne (écarts-types)")
    ax.set_title("Famille A : profil par parlement", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=110)
    plt.close(fig)


def main() -> None:
    A, D = family_columns("A"), family_columns("D")
    cols = ["id", "date", "source"] + A + D + PROXIES + ["nrc_word_coverage", "ctx_lexical_emotional_magnitude_mean"]
    tr = pd.read_parquet(DATA / "parquet" / "x_train_final.parquet", columns=cols)
    te = pd.read_parquet(DATA / "parquet" / "x_test_final.parquet", columns=[c for c in cols if c in A + D])
    s = tr.sample(N_SAMPLE, random_state=SEED)
    L = []

    # --- Family A ---
    dA = describe(tr, A)
    L += ["# EDA familles A et D", f"Train {len(tr):,} lignes, test {len(te):,}. Cibles de substitution : {PROXIES}.",
          "", "## A — description", dA.to_markdown()]
    prof = source_profile(tr, A)
    plot_source_heatmap(prof, "A_source_profile.png")
    L += ["", "## A — profil par source (z-scores)", prof.to_markdown()]
    red = redundant_pairs(s, A)
    L += ["", "## A — paires redondantes (|Spearman| > 0.9)", *[f"- {a} ~ {b} : {c}" for a, b, c in red]]
    ks = pd.Series({c: ks_2samp(s[c], te[c].sample(N_SAMPLE // 2, random_state=SEED)).statistic for c in A + D})
    L += ["", f"## Dérive train/test (KS max sur A+D) : {ks.max():.4f} ({ks.idxmax()})"]
    nw = np.expm1(tr["log_n_words"])
    anomalies = {
        "0 mot": (nw < 0.5).sum(), "< 10 mots": (nw < 10).sum(), "> 5000 mots": (nw > 5000).sum(),
        "max_word_length > 30": (tr["max_word_length"] > 30).sum(),
        "uppercase_word_fraction > 0.3": (tr["uppercase_word_fraction"] > 0.3).sum(),
        "nrc_word_coverage == 0": (tr["nrc_word_coverage"] == 0).sum(),
    }
    L += ["", "## A — cas particuliers (train)", *[f"- {k} : {v:,}" for k, v in anomalies.items()]]
    short = tr.assign(short=nw < 10).groupby("short")[PROXIES].agg(["mean", "std"]).round(3)
    L += ["", "Cibles de substitution selon la longueur (< 10 mots) :", short.to_markdown()]
    words_by_src = nw.groupby(tr["source"]).describe(percentiles=[.1, .5, .9])[["10%", "50%", "90%"]].round(0)
    L += ["", "Nombre de mots par source :", words_by_src.to_markdown()]
    pc = proxy_corr(s, A).sort_values("nrc_A_mean_within_mean", key=abs, ascending=False)
    L += ["", "## A — corrélation (Spearman) avec les cibles de substitution", pc.to_markdown()]
    plot_trends(tr, ["log_n_words", "exclamation_density", "question_density", "interruption_cue_present",
                     "uppercase_word_fraction", "negation_word_fraction"], "A_trends.png")

    # --- Family D ---
    g = tr[D]
    zero = (g.abs().sum(axis=1) == 0)
    norm = np.linalg.norm(g.values, axis=1)
    pca = PCA(n_components=20, random_state=SEED).fit(StandardScaler().fit_transform(s[D]))
    cum = np.cumsum(pca.explained_variance_ratio_)
    L += ["", "## D — GloVe", f"- vecteurs nuls : {zero.sum():,} ; NaN : {int(g.isna().sum().sum()):,}",
          f"- norme : p1={np.percentile(norm, 1):.3f} p50={np.median(norm):.3f} p99={np.percentile(norm, 99):.3f}",
          f"- ACP : 5 comp. = {cum[4]:.0%}, 10 = {cum[9]:.0%}, 20 = {cum[19]:.0%} de la variance",
          "- norme moyenne par source : " + ", ".join(f"{k}={v:.3f}" for k, v in pd.Series(norm).groupby(tr['source'].values).mean().items())]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    acc_d = cross_val_score(clf, s[D].fillna(0), s["source"], cv=3).mean()
    acc_a = cross_val_score(clf, s[A].fillna(0), s["source"], cv=3).mean()
    L += [f"- précision pour deviner la source : D={acc_d:.3f}, A={acc_a:.3f} (hasard 0.25)"]
    pcd = proxy_corr(s, D)
    top = pcd.reindex(pcd["nrc_V_mean_all"].abs().sort_values(ascending=False).index).head(8)
    L += ["", "Top dimensions GloVe corrélées aux cibles de substitution :", top.to_markdown()]

    # --- Information content (linear ridge R2 on proxies) ---
    L += ["", "## Contenu informatif (ridge linéaire, R2 CV 5 plis, 200k lignes)"]
    rows = []
    for p in PROXIES:
        rows.append({"cible": p, "A": ridge_r2(s[A], s[p]), "D": ridge_r2(s[D], s[p]), "A+D": ridge_r2(s[A + D], s[p])})
    L.append(pd.DataFrame(rows).round(3).to_markdown(index=False))

    (REP / "eda_A_D.md").write_text("\n".join(L))
    print("\n".join(l for l in L if l.startswith(("##", "- ", "Train"))))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
