"""Feature engineering.

Rules (they keep the pipeline leak-free and the inference path trivial):
  * every function in FEATURE_SETS is row-wise and stateless: ``fn(df) -> df``;
  * anything that learns from data (target / frequency encoding, scalers...) must
    be fitted inside the CV folds, never here;
  * add a new named set instead of editing an existing one, so experiments stay comparable.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


from .data import is_cat_like as _is_cat


def fe_missing_count(df: pd.DataFrame) -> pd.DataFrame:
    """Number of missing answers per row — often predictive in survey data."""
    df["n_missing"] = df.isna().sum(axis=1).astype("int16")
    return df


# ---------------------------------------------------------------- family A (style / length / punctuation)
A_REDUNDANT = ["log_n_tokens", "hapax_type_fraction", "question_present", "exclamation_present"]  # |rho| > 0.96


def fe_A(df: pd.DataFrame) -> pd.DataFrame:
    """Length regimes, length-corrected richness, absolute punctuation counts, within-chamber z-scores.

    Uses only row values plus the frozen target-free per-source means (hk.preprocess).
    """
    from .preprocess import A_SOURCE_Z, load_stats
    n_words = np.expm1(df["log_n_words"])
    n_tokens = np.expm1(df["log_n_tokens"])
    df["n_words"] = n_words.astype("float32")
    df["is_short"] = (n_words < 10).astype("int8")
    df["is_empty"] = (n_words < 1).astype("int8")
    # type/token ratio mechanically falls with length; Guiraud's index = types / sqrt(words) does not.
    df["guiraud"] = (df["type_token_ratio"] * np.sqrt(n_words)).astype("float32")
    df["n_exclamations"] = (df["exclamation_density"] / 100 * n_tokens).round().astype("float32")
    df["n_questions"] = (df["question_density"] / 100 * n_tokens).round().astype("float32")
    df["emotive_punct_density"] = (df["exclamation_density"] + df["question_density"]
                                   + df["ellipsis_density"] + df["repeated_punctuation_density"]).astype("float32")
    # A "!" in the Assemblée is not the same signal as in the US Congress (almost none there).
    st = load_stats()
    src = df["source"].astype(str)
    for c in A_SOURCE_Z:
        df[f"{c}_src_z"] = ((df[c] - src.map(st["src_mean"][c])) / src.map(st["src_std"][c])).astype("float32")
    return df.drop(columns=[c for c in A_REDUNDANT if c in df.columns])


# ---------------------------------------------------------------- family D (GloVe 50D mean vectors)
def fe_D(df: pd.DataFrame) -> pd.DataFrame:
    """Raw GloVe kept; adds norm, lexicon axis, lexicon-vs-semantics gap, atypicality and cluster distances.

    The ridge, centroids and KMeans are frozen target-free statistics (hk.preprocess).
    """
    from .preprocess import GLOVE, _clean_directions, load_stats
    st = load_stats()
    g = df[GLOVE].to_numpy(dtype="float64", copy=True)
    ok = ~np.isnan(g).any(axis=1)
    df["glove_norm"] = np.linalg.norm(np.nan_to_num(g), axis=1).astype("float32")
    gc = np.full_like(g, np.nan)
    gc[ok] = _clean_directions(g[ok], st["glove_mu"], st["glove_top"])

    # Lexicon axis: what the global meaning of the speech predicts for the NRC word average.
    for t, short in (("nrc_V_mean", "V"), ("nrc_A_mean", "A")):
        proj = np.full(len(df), np.nan)
        proj[ok] = st["lexicon_ridge"][t].predict(g[ok])
        df[f"glove_proj_{short}"] = proj.astype("float32")
        if t in df.columns:  # gap = negation, irony, politeness formulas...
            df[f"lex_minus_sem_{short}"] = (df[t] - proj).astype("float32")

    def cos_to(centroids: np.ndarray) -> np.ndarray:
        return np.where(ok, np.einsum("ij,ij->i", np.nan_to_num(gc), centroids), np.nan).astype("float32")

    src = df["source"].astype(str).to_numpy()
    zero = np.zeros(len(GLOVE))
    df["cos_src_centroid"] = cos_to(np.stack([st["src_centroid"].get(s, zero) for s in src]))
    years = df["year"].fillna(-1).astype(int).to_numpy() if "year" in df else np.full(len(df), -1)
    df["cos_src_year_centroid"] = cos_to(np.stack([st["src_year_centroid"].get((s, y), st["src_centroid"].get(s, zero))
                                                   for s, y in zip(src, years)]))
    df["cos_procedural"] = cos_to(np.tile(st["procedural_centroid"], (len(df), 1)))

    dist = np.full((len(df), st["kmeans"].n_clusters), np.nan, dtype="float32")
    dist[ok] = st["kmeans"].transform(gc[ok])
    df = pd.concat([df, pd.DataFrame(dist, index=df.index, columns=[f"glove_km_dist_{k:02d}" for k in range(dist.shape[1])])], axis=1)
    return df


# --- Families B (nrc_*) and H (ctx_*): NRC VAD lexicon scores ----------------

def _bh_filler_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Columns holding a filler (0.5 or 0) because the words they need are absent."""
    n_hits = np.expm1(df["nrc_hit_count_log"]).round()
    scores = [c for c in df.columns if c.startswith(("nrc_", "ctx_"))
              and c not in ("nrc_hit_count_log", "nrc_word_coverage")]
    masks = {c: n_hits == 0 for c in scores}
    for c in ("ctx_valence_abs_adjacent_change", "ctx_arousal_abs_adjacent_change",
              "ctx_mixed_valence_local_fraction"):
        masks[c] = n_hits < 2
    masks["ctx_arousal_mean_negative"] = df["nrc_V_fraction_below_040"] == 0
    masks["ctx_arousal_mean_positive"] = df["nrc_V_fraction_above_060"] == 0
    masks["ctx_valence_std_high_arousal"] = df["ctx_high_arousal_fraction"] == 0
    for c in ("ctx_negation_scope_valence_mean", "ctx_negation_scope_arousal_mean"):
        masks[c] = df["ctx_negation_scope_hit_fraction"] == 0
    masks["ctx_intensifier_scope_magnitude_mean"] = df["ctx_intensifier_scope_hit_fraction"] == 0
    for c in ("ctx_before_exclamation_arousal_mean", "ctx_after_question_valence_mean"):
        masks[c] = df[c] == 0.5   # no count of "!" / "?" available: exact 0.5 as proxy
    return masks


def fe_bh_fillers_nan(df: pd.DataFrame) -> pd.DataFrame:
    """B/H fillers -> NaN, so trees learn a separate branch for 'absent' instead of 'neutral'."""
    for col, mask in _bh_filler_masks(df).items():
        df.loc[mask, col] = np.nan
    return df


def fe_bh_combos(df: pd.DataFrame) -> pd.DataFrame:
    """Combinations of B/H columns that trees cannot build with single-column splits."""
    n_hits = np.expm1(df["nrc_hit_count_log"]).round()
    for d in "VAD":   # mean over few words is noisy: shrink towards neutral 0.5
        df[f"nrc_{d}_shrunk"] = (n_hits * df[f"nrc_{d}_mean"] + 3 * 0.5) / (n_hits + 3)
    for d in "VA":    # net polarity
        df[f"nrc_{d}_balance"] = df[f"nrc_{d}_fraction_above_060"] - df[f"nrc_{d}_fraction_below_040"]
    # words after a negation have their valence flipped (v -> 1 - v)
    share = df["ctx_negation_scope_hit_fraction"]
    v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5)
    df["nrc_V_mean_negadj"] = df["nrc_V_mean"] + share * (1 - 2 * v_neg)
    return df


FEATURE_SETS: dict[str, list] = {
    "base": [],
    "missing": [fe_missing_count],
    "A": [fe_A],
    "D": [fe_D],
    "AD": [fe_A, fe_D],
    "bh_nan": [fe_bh_fillers_nan],
    "bh_combos": [fe_bh_combos],
    "bh_combos_nan": [fe_bh_combos, fe_bh_fillers_nan],   # combos first: computed on raw values
    # everything: fe_D and B/H combos read raw nrc_* values, so fillers -> NaN comes last
    "ADBH": [fe_A, fe_D, fe_bh_combos, fe_bh_fillers_nan],
}


def clean_names(df: pd.DataFrame) -> pd.DataFrame:
    """LightGBM rejects some characters in column names."""
    df.columns = [re.sub(r"[\[\]{}\":,<>]", "_", str(c)) for c in df.columns]
    return df


def build(df: pd.DataFrame, name: str = "base") -> pd.DataFrame:
    df = clean_names(df.copy())
    for fn in FEATURE_SETS[name]:
        df = fn(df)
    return df


def align_categories(train: pd.DataFrame, test: pd.DataFrame):
    """Give train and test identical categorical dtypes. Returns (train, test, dtypes)."""
    train, test = train.copy(), test.copy()
    dtypes = {}
    for col in train.columns:
        if _is_cat(train[col]) or (col in test and _is_cat(test[col])):
            vals = pd.concat([train[col], test[col]]).astype("object")
            dtypes[col] = pd.CategoricalDtype(pd.Index(vals.dropna().unique()))
    return apply_dtypes(train, dtypes), apply_dtypes(test, dtypes), dtypes


def apply_dtypes(df: pd.DataFrame, dtypes: dict) -> pd.DataFrame:
    """Cast columns to stored categorical dtypes (unknown categories become NaN)."""
    for col, dt in dtypes.items():
        if col in df:
            df[col] = df[col].astype("object").astype(dt)
    return df



ALIGNED_PAIRS = [
    ("native_first_singular_density", "en_pronoun_i_density", "1sg"),
    ("native_first_plural_density", "en_pronoun_we_density", "1pl"),
    ("native_second_person_density", "en_pronoun_you_density", "2p"),
    ("native_third_person_density", "en_pronoun_they_density", "3p"),
    ("native_negations_density", "en_negation_density", "neg"),
    ("native_obligation_density", "en_obligation_density", "oblig"),
    ("native_certainty_density", "en_certainty_density", "cert"),
    ("native_contrast_density", "en_contrast_density", "contrast"),
    ("native_cause_density", "en_causal_density", "causal"),
    ("native_conditional_density", "en_conditional_density", "cond"),
    ("native_positive_frame_density", "en_positive_frame_density", "pos"),
    ("native_negative_frame_density", "en_negative_frame_density", "neg_frame"),
    ("native_address_density", "en_polite_address_density", "address"),
    ("native_question_sentence_fraction", "en_question_sentence_fraction", "q_frac"),
    ("native_exclamation_sentence_fraction", "en_exclamation_sentence_fraction", "excl_frac"),
    ("native_word_bigram_repetition", "en_word_bigram_repetition", "bigram_rep"),
]

def extract_and_prune_fg_correlations(
    df: pd.DataFrame,
    aligned_pairs: list = ALIGNED_PAIRS,
    threshold: float = 0.90,
    method: str = "pearson",
):
    f_cols = [c for c in df.columns if c.startswith("native_")]
    g_cols = [c for c in df.columns if c.startswith("en_")]
    fg_cols = f_cols + g_cols

    # 1. Extraction de toutes les paires > threshold
    corr_mat = df[fg_cols].corr(method=method)
    mask = np.triu(np.ones(corr_mat.shape, dtype=bool), k=1)
    pairs = (
        corr_mat.where(mask)
        .stack()
        .reset_index()
        .rename(columns={"level_0": "feature_1", "level_1": "feature_2", 0: "corr"})
    )
    high_pairs = pairs[pairs["corr"] > threshold].sort_values("corr", ascending=False).reset_index(drop=True)

    # 2. Identification des paires déjà moyennées dans build_fg_features -> Keep NONE
    mean_map = {frozenset([nat, en]): f"fg_mean_{name}" for nat, en, name in aligned_pairs}
    high_pairs["fg_mean_col"] = high_pairs.apply(
        lambda r: mean_map.get(frozenset([r["feature_1"], r["feature_2"]]), None),
        axis=1,
    )

    cols_to_drop = set()
    for _, row in high_pairs.dropna(subset=["fg_mean_col"]).iterrows():
        cols_to_drop.add(row["feature_1"])
        cols_to_drop.add(row["feature_2"])

    # 3. Sur les paires restantes > threshold -> Keep ONE par composante corrélée
    # Priorité : variables en_* (plus denses) puis variance maximale
    remaining_cols = [c for c in fg_cols if c not in cols_to_drop]
    sub_corr = corr_mat.loc[remaining_cols, remaining_cols]
    variances = df[remaining_cols].var()
    ordered_cols = sorted(
        remaining_cols,
        key=lambda c: (0 if c.startswith("en_") else 1, -variances[c]),
    )

    for col in ordered_cols:
        if col in cols_to_drop:
            continue
        partners = [
            other for other in ordered_cols
            if other != col and other not in cols_to_drop and sub_corr.loc[col, other] > threshold
        ]
        for partner in partners:
            cols_to_drop.add(partner)

    # 4. Traçabilité ligne par ligne
    def annotate_decision(row):
        if pd.notna(row["fg_mean_col"]):
            return f"Keep NONE ({row['fg_mean_col']})"
        if row["feature_1"] not in cols_to_drop:
            return f"Keep ONE: {row['feature_1']}"
        if row["feature_2"] not in cols_to_drop:
            return f"Keep ONE: {row['feature_2']}"
        return "Drop BOTH (redondant avec un représentant conservé)"

    high_pairs["decision"] = high_pairs.apply(annotate_decision, axis=1)
    kept_fg_cols = [c for c in fg_cols if c not in cols_to_drop]

    return high_pairs, sorted(cols_to_drop), kept_fg_cols


def fe_FG(df: pd.DataFrame) -> pd.DataFrame:
    eps = 1e-6
    out = pd.DataFrame(index=df.index)
    
    native_cols = [c for c in df.columns if c.startswith("native_")]
    en_cols = [c for c in df.columns if c.startswith("en_")]

    # 1. Paires cross-lingues (consensus et divergence)
    aligned_pairs = [
        ("native_first_singular_density", "en_pronoun_i_density", "1sg"),
        ("native_first_plural_density", "en_pronoun_we_density", "1pl"),
        ("native_second_person_density", "en_pronoun_you_density", "2p"),
        ("native_third_person_density", "en_pronoun_they_density", "3p"),
        ("native_negations_density", "en_negation_density", "neg"),
        ("native_obligation_density", "en_obligation_density", "oblig"),
        ("native_certainty_density", "en_certainty_density", "cert"),
        ("native_contrast_density", "en_contrast_density", "contrast"),
        ("native_cause_density", "en_causal_density", "causal"),
        ("native_conditional_density", "en_conditional_density", "cond"),
        ("native_positive_frame_density", "en_positive_frame_density", "pos"),
        ("native_negative_frame_density", "en_negative_frame_density", "neg_frame"),
        ("native_address_density", "en_polite_address_density", "address"),
        ("native_question_sentence_fraction", "en_question_sentence_fraction", "q_frac"),
        ("native_exclamation_sentence_fraction", "en_exclamation_sentence_fraction", "excl_frac"),
        ("native_word_bigram_repetition", "en_word_bigram_repetition", "bigram_rep"),
    ]
    for nat_c, en_c, name in aligned_pairs:
        out[f"fg_mean_{name}"] = 0.5 * (df[nat_c] + df[en_c])
        out[f"fg_diff_{name}"] = df[en_c] - df[nat_c]

    # 2. Balances rhétoriques et symétrie manquante
    out["native_negative_positive_frame_ratio"] = (
        (df["native_negative_frame_density"] + 0.01) /
        (df["native_negative_frame_density"] + df["native_positive_frame_density"] + 0.02)
    )
    out["en_net_sentiment"] = df["en_positive_frame_density"] - df["en_negative_frame_density"]
    out["native_net_sentiment"] = df["native_positive_frame_density"] - df["native_negative_frame_density"]
    
    out["en_we_vs_i"] = df["en_pronoun_we_density"] - df["en_pronoun_i_density"]
    out["en_we_vs_they"] = df["en_pronoun_we_density"] - df["en_pronoun_they_density"]
    out["en_epistemic_balance"] = df["en_certainty_density"] - df["en_hedging_density"]
    out["en_stance_balance"] = (df["en_cooperation_density"] + df["en_thanks_density"]) - df["en_confrontation_density"]
    out["en_temporal_focus"] = df["en_future_density"] - df["en_past_density"]
    out["en_intensity_balance"] = df["en_intensifier_density"] - df["en_downtoner_density"]

    # 3. Gradients positionnels (arc rhétorique)
    out["en_negation_shift"] = df["en_negation_last_third"] - df["en_negation_first_third"]
    out["en_hedge_shift"] = df["en_hedge_last_third"] - df["en_hedge_first_third"]
    out["native_question_shift"] = df["native_question_last_quarter"] - df["native_question_first_quarter"]
    out["native_exclamation_shift"] = df["native_exclamation_last_quarter"] - df["native_exclamation_first_quarter"]
    out["en_question_end_conc"] = df["en_question_last_quarter"] / (df["en_question_sentence_fraction"] + eps)

    # 4. Profil de sparsité et longueur implicite
    out["fg_nnz_native"] = (df[native_cols] > 0).sum(axis=1).astype("int16")
    out["fg_nnz_en"] = (df[en_cols] > 0).sum(axis=1).astype("int16")
    out["fg_nnz_ratio_en_nat"] = (out["fg_nnz_en"] + 1) / (out["fg_nnz_native"] + 1)

    word_densities = [c for c in en_cols if c.endswith("_density")]
    min_pos_density = df[word_densities].replace(0, np.nan).min(axis=1)
    out["en_implied_min_words"] = (1.0 / min_pos_density).fillna(0).clip(upper=500)

    # 5. Regroupement des cues rares et interactions
    out["native_any_stage_event"] = (
        (df["native_applause_cue"] > 0) |
        (df["native_laughter_cue"] > 0) |
        (df["native_interruption_cue"] > 0) |
        (df["native_bracketed_stage_density"] > 0) |
        (df["native_square_bracket_density"] > 0)
    ).astype("int8")
    out["en_direct_challenge"] = df["en_pronoun_you_density"] * df["en_question_sentence_fraction"]

    # Conversion en float32 pour limiter l'empreinte mémoire sur 870k lignes
    float_cols = out.select_dtypes(include=["float64"]).columns
    out[float_cols] = out[float_cols].astype("float32")
    # 2. Identifier les colonnes brutes redondantes et les retirer
    _ , dropped_cols, _ = extract_and_prune_fg_correlations(df, threshold=0.90)
    return pd.concat([df.drop(columns=dropped_cols), out], axis=1)