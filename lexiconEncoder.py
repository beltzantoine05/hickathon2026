import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge


def build_custom_lexicon(
    df: pd.DataFrame,
    feature_weights: dict[str, float] | None = None,
    text_col: str = "clean_text",
    min_df: int = 25,
    max_features: int = 80_000,
    alpha: float = 30.0,
    method: str = "ridge",
    stretch_to_unit: bool = True,
) -> dict[str, float]:
    """
    Génère un dictionnaire Python {mot: score_entre_0_et_1} à partir du dataset complet.

    Paramètres
    ----------
    csv_path : str
        Chemin vers le fichier CSV complet (869 896 lignes).
    feature_weights : dict[str, float] | None
        Dictionnaire {nom_colonne: poids_signé} définissant la dimension du lexique.
        Un poids négatif inverse la feature (1 - x).
    min_df : int
        Nombre minimum de documents contenant le mot (filtre les fautes/hapax).
    alpha : float
        Force de régularisation (évite les scores extrêmes 0 ou 1 sur les mots rares).
    method : {"ridge", "bayes"}
        - "ridge" : isole la contribution marginale de chaque mot via Ridge sur TF-IDF.
        - "bayes" : moyenne pondérée des scores documentaires avec lissage bayésien.
    stretch_to_unit : bool
        Si True, étire la distribution finale (quantiles 0.1% - 99.9%) sur tout [0, 1].
    """

    """
    # Exemple par défaut : lexique d'orientation affective & rhétorique positive/constructive
    if feature_weights is None:
        feature_weights = {
            "nrc_V_mean": 0.35,
            "nrc_A_mean": 0.15,
            "nrc_D_mean": 0.15,
            "en_positive_frame_density": 0.15,
            "en_cooperation_density": 0.05,
            "en_negative_frame_density": -0.10,
            "en_confrontation_density": -0.05,
        }"""

    # 1. Chargement sélectif des colonnes nécessaires (faible empreinte mémoire)
    required_cols = [text_col] + list(feature_weights.keys())
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes manquantes dans df : {missing}")  
        
    # 2. Calcul du score documentaire s_i dans [0, 1] à partir des features
    doc_score = np.zeros(len(df), dtype=np.float64)
    total_abs_weight = 0.0

    for col, weight in feature_weights.items():
        vals = df[col].to_numpy(dtype=np.float64)
        # Normalisation robuste par quantiles [1%, 99%] pour aligner les échelles
        q01, q99 = np.nanquantile(vals, [0.01, 0.99])
        if q99 > q01:
            norm_vals = np.clip((vals - q01) / (q99 - q01), 0.0, 1.0)
        else:
            norm_vals = np.full_like(vals, 0.5)

        if weight < 0:
            norm_vals = 1.0 - norm_vals

        doc_score += abs(weight) * norm_vals
        total_abs_weight += abs(weight)

    doc_score /= max(total_abs_weight, 1e-12)
    mu_0 = float(np.mean(doc_score))

    # 3. Extraction vectorisée des mots (FR + EN, >= 3 lettres, sans chiffres)
    texts = df[text_col].fillna("").astype(str)
    token_regex = r"(?u)\b[a-zA-ZÀ-ÿ]{3,}\b"

    if method == "ridge":
        vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=token_regex,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        X = vectorizer.fit_transform(texts)
        vocab = vectorizer.get_feature_names_out()

        # Résolution rapide par moindres carrés régularisés (LSQR) sur matrice creuse
        reg = Ridge(alpha=alpha, solver="lsqr", tol=1e-4)
        reg.fit(X, doc_score - mu_0)
        raw_word_scores = mu_0 + reg.coef_

    elif method == "bayes":
        vectorizer = CountVectorizer(
            lowercase=True,
            token_pattern=token_regex,
            min_df=min_df,
            max_features=max_features,
            dtype=np.float32,
        )
        X_counts = vectorizer.fit_transform(texts)
        vocab = vectorizer.get_feature_names_out()

        word_counts = np.asarray(X_counts.sum(axis=0)).ravel()
        weighted_sums = np.asarray(X_counts.T @ doc_score).ravel()
        raw_word_scores = (weighted_sums + alpha * mu_0) / (word_counts + alpha)

    else:
        raise ValueError("method doit être 'ridge' ou 'bayes'")

    # 4. Projection stricte dans [0, 1]
    if stretch_to_unit:
        lo, hi = np.quantile(raw_word_scores, [0.001, 0.999])
        final_scores = np.clip((raw_word_scores - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    else:
        final_scores = np.clip(raw_word_scores, 0.0, 1.0)

    # 5. Construction du dictionnaire Python trié par score décroissant
    order = np.argsort(-final_scores)
    lexicon: dict[str, float] = {
        str(vocab[i]): round(float(final_scores[i]), 6) for i in order
    }
    return lexicon

"""
# --- Exemple d'exécution ---
if __name__ == "__main__":
    # Personnalisez les features selon le sens que vous voulez donner au poids [0, 1]
    mes_features = {
        "nrc_V_mean": 0.40,
        "nrc_A_mean": 0.15,
        "nrc_D_mean": 0.15,
        "en_positive_frame_density": 0.15,
        "en_negative_frame_density": -0.15,
    }

    mon_lexique = build_custom_lexicon(
        csv_path="../data/x_train_final.csv",          # Votre fichier complet de 869 896 lignes
        feature_weights=mes_features,
        min_df=25,                     # Augmenter à 25-50 sur 870k lignes
        alpha=30.0,
        method="ridge",
    )

    print(f"Taille du lexique généré : {len(mon_lexique)} mots")
    print("Top 10 (poids proches de 1) :", list(mon_lexique.items())[:10])
    print("Bottom 10 (poids proches de 0) :", list(mon_lexique.items())[-10:])

    # Sauvegarde optionnelle sur disque
    with open("custom_lexicon.json", "w", encoding="utf-8") as f:
        json.dump(mon_lexique, f, ensure_ascii=False, indent=2)
"""

WEIGHTS_VALENCE = {
    # Noyau lexical & sémantique (64 %)
    "nrc_V_mean_negadj": 0.22,
    "nrc_V_shrunk": 0.14,
    "nrc_V_balance": 0.08,
    "glove_proj_V": 0.10,
    "en_net_sentiment": 0.05,
    "native_net_sentiment": 0.05,
    # Contexte émotionnel local (28 %)
    "ctx_positive_high_arousal_fraction": 0.07,
    "ctx_extreme_positive_fraction": 0.06,
    "ctx_negative_high_arousal_fraction": -0.08,
    "ctx_extreme_negative_fraction": -0.07,
    # Ton rhétorique (8 %)
    "en_stance_balance": 0.05,
    "en_thanks_density": 0.03,
}

WEIGHTS_AROUSAL = {
    # Arousal lexical & sémantique (40 %)
    "nrc_A_shrunk": 0.22,
    "nrc_A_balance": 0.08,
    "glove_proj_A": 0.10,
    # Dynamique émotionnelle locale (34 %)
    "ctx_lexical_emotional_magnitude_mean": 0.12,
    "ctx_high_arousal_fraction": 0.10,
    "ctx_emotional_run_mean": 0.06,
    "ctx_intensifier_scope_magnitude_mean": 0.06,
    # Expressivité typographique & rhétorique (26 %)
    "emotive_punct_density": 0.07,
    "exclamation_density_src_z": 0.07,
    "uppercase_word_fraction_src_z": 0.04,
    "en_emphasis_density": 0.04,
    "en_intensity_balance": 0.04,
}

WEIGHTS_STANCE = {
    # Coopération & soutien (58 %)
    "en_stance_balance": 0.20,
    "en_cooperation_density": 0.12,
    "en_thanks_density": 0.10,
    "fg_mean_pos": 0.10,
    "native_applause_cue": 0.06,
    # Confrontation & opposition (42 %)
    "en_confrontation_density": -0.14,
    "en_direct_challenge": -0.08,
    "fg_mean_neg": -0.08,
    "negation_word_fraction_src_z": -0.06,
    "native_interruption_cue": -0.06,
}

WEIGHTS_AUTHORITY = {
    "nrc_D_shrunk": 0.25,
    "en_epistemic_balance": 0.20,
    "fg_mean_cert": 0.15,
    "fg_mean_oblig": 0.10,
    "en_hedging_density": -0.15,
    "native_uncertainty_density": -0.10,
    "en_downtoner_density": -0.05,
}
