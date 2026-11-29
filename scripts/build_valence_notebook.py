"""Generate valence_pipeline.ipynb: the valence submission pipeline, one explained step per cell.

Run:  .venv/bin/python scripts/build_valence_notebook.py
The notebook recomputes every step explicitly (frozen parameters shown) and checks at the end that the result is
identical to the official pipeline (`python -m hk.unsup predict --name s38_valence_short`).
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Hi!ckathon 2026 — Pipeline de prédiction de la **valence**

> *The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
> Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.* — Licence : LGPL v3.

**Objectif.** Prédire, pour chaque discours parlementaire, la valence `valence_chunks_weighted_mean` (entre 0 et 1).
Il n'y a **pas d'étiquettes d'entraînement** : la cible est construite à partir de lexiques, de règles et d'un calage
sur la métrique (CCC de Lin), étape par étape. Score obtenu sur le leaderboard intermédiaire : **0,64**.

**Vue d'ensemble de la recette** (soumission `s38_valence_short`) :

| # | Étape | Idée en une phrase |
|---|---|---|
| 1 | Mesure du lexique NRC + négation | moyenne de la valence des mots, inversée après « not / ne… pas » |
| 2 | 2ᵉ mesure pour le français | le lexique appliqué au texte français d'origine, moyennée avec la mesure des organisateurs (faite sur une traduction) |
| 3 | Anglais sans politesse | la mesure recalculée en ignorant « hon. Friend », « amendment »… |
| 4 | Rétrécissement | un discours de 3 mots est peu fiable : on le tire vers la moyenne |
| 5 | Intensifieurs | « très », « deeply » accentuent l'écart à la neutralité |
| 6 | VADER | un 2ᵉ instrument anglais (lexique + règles) |
| 7 | Distillation GloVe | un petit modèle auxiliaire garde la part du score expliquée par le sens global |
| 8 | Distillation texte | un 2ᵉ modèle auxiliaire (TF-IDF + ridge) garde la part du score expliquée par les mots du texte |
| 9 | Longueur du discours | à sens égal, les discours courts sont plus positifs (découvert par une sonde du leaderboard) |
| 10 | Calage par parlement | moyenne et écart-type de chaque parlement ajustés à ceux de la cible |

**Ressources externes** (documentées comme demandé par les organisateurs) : lexique **NRC VAD v2.1** et sa
traduction française (v1), **NLTK** (VADER, raciniseur Snowball), **scikit-learn / LightGBM**. Aucun modèle
pré-entraîné. Les deux modèles des étapes 7 et 8 sont entraînés de zéro, sur le train, à reproduire **notre propre
score** (aucune étiquette n'existe dans cette tâche) ; modèles auxiliaires autorisés par écrit par les organisateurs.

**Transparence du code.** Le notebook recalcule lui-même chaque étape de la recette. Les seules fonctions importées
du dossier `hk/` (le même code que celui qui a produit les soumissions) sont listées ci-dessous ; leur code source
complet est affiché en **annexe A**, et l'**annexe B** réentraîne les deux modèles auxiliaires depuis le train pour
vérifier qu'ils donnent bien les modèles figés utilisés ici.

| Fonction importée | Fichier | Rôle |
|---|---|---|
| `nrc.lexicons`, `nrc.speech_scores` | `hk/nrc.py` | lecture des lexiques ; valence NRC d'un texte (négation, racines françaises, filtre de politesse) |
| `preprocess.prepare_frame`, `preprocess.add_own_nrc`, `data.reduce_memory` | `hk/preprocess.py`, `hk/data.py` | prétraitement : nos mesures NRC et VADER par discours |
| `valence_distil.fit` / `load` | `hk/valence_distil.py` | entraînement / chargement du modèle GloVe (étape 7) |
| `valence_distil_text.fit` / `load` | `hk/valence_distil_text.py` | entraînement / chargement du modèle texte (étape 8) |
| `valence_length.fit` / `load` | `hk/valence_length.py` | statistiques figées de la longueur (étape 9) |
| `unsup.predict_frame` | `hk/unsup.py` | pipeline officiel, utilisé **seulement** pour le contrôle final d'égalité |

Tous ces fichiers ont été écrits pendant le hackathon (historique git), sauf `hk/data.py` et `hk/config.py` :
utilitaires génériques de notre kit préparé avant la sortie du sujet (lecture des CSV, chemins), sans aucune méthode
propre à la tâche.
""")

md("""
## 0. Paramètres
Le seul réglage à modifier : le fichier à prédire (même format que `x_test_final.csv`, avec la colonne `clean_text`).
""")
code("""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd

INPUT_FILE = "data/x_test_final.csv"    # fichier de l'examinateur (ex. "train.csv"), format de x_*_final.csv
N_ROWS = 10000                          # consigne de l'assessment : seulement les 10 000 premières lignes
DEMO_4_PARLEMENTS = False               # True = démo : 2 500 discours de chaque parlement (toutes les étapes visibles)
OUTPUT_FILE = "predictions_valence.csv"  # fichier de sortie
SPEC_NAME = "s38_valence_short"             # recette et calage figés de la soumission finale

import os
ROOT = Path.cwd()
while not (ROOT / "hk").exists() and ROOT != ROOT.parent:   # le notebook peut être lancé depuis un sous-dossier
    ROOT = ROOT.parent
os.chdir(ROOT)
if DEMO_4_PARLEMENTS:                   # démo : échantillon mixte, pour que chaque étape (FR et EN) soit visible
    INPUT_FILE = "logs/demo_mixed_10k.csv"
    x = pd.read_parquet("data/parquet/x_test_final.parquet")
    x = x.groupby("source", observed=True, group_keys=False).sample(2500, random_state=0)
    txt = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"]
    x.assign(clean_text=txt.reindex(x["id"]).to_numpy()).to_csv(INPUT_FILE, index=False)
spec = json.loads((ROOT / "hk/assets/specs" / f"{SPEC_NAME}.json").read_text())["valence"]
t_start = time.time()
print("projet :", ROOT, "| recette :", spec["recipe"])
""")

md("""
## 1. Prérequis
Les lexiques ne sont pas dans le dépôt (licence non commerciale) : ils se téléchargent une fois avec
`python -m hk.nrc download` (NRC) et `python -c "import nltk; nltk.download('vader_lexicon')"` (VADER).
La cellule vérifie qu'ils sont bien là.
""")
code("""
from hk import nrc
uni, mwe, fr_uni = nrc.lexicons()          # lève une erreur claire si le lexique NRC manque
from nltk.sentiment.vader import SentimentIntensityAnalyzer
SentimentIntensityAnalyzer()               # lève une erreur si le lexique VADER manque
print(f"NRC : {len(uni):,} mots anglais, {len(mwe):,} expressions, {len(fr_uni):,} mots français | VADER : OK")
""")

md("""
## 2. Chargement et prétraitement
`prepare_frame` lit le texte de chaque discours et ajoute, sans aucun apprentissage :
- **dates** (année, mois…), formules de procédure, vecteurs GloVe vides marqués comme manquants ;
- **`own_V_s` / `own_n_s`** : notre valence NRC sur le **texte français d'origine** (mots ramenés à leur racine, Snowball) et le nombre de mots reconnus ;
- **`own_V_f` / `own_n_f`** : notre valence NRC sur le texte anglais, **sans les mots de politesse et de procédure** ;
- **`vader_f`** : le score VADER des discours anglais (lexique de politesse retiré aussi).

Lecture exactement comme demandé pour l'assessment : `pd.read_csv(INPUT_FILE, nrows=10000)`. Le texte brut
(`clean_text`) est gardé à part pour l'étape 8.
""")
code("""
from hk.preprocess import prepare_frame
from hk.data import reduce_memory
raw = pd.read_csv(INPUT_FILE, nrows=N_ROWS, low_memory=False)         # import limité aux 10 000 premières lignes
assert {"id", "source", "clean_text"} <= set(raw.columns), "colonnes id / source / clean_text attendues"
df = reduce_memory(prepare_frame(raw.copy()))
df = df.assign(clean_text=raw.set_index("id")["clean_text"].reindex(df["id"]).to_numpy())
src = df["source"].astype(str).to_numpy()
FR = np.isin(src, ["assemblee", "senat"]); EN = ~FR
print(f"{len(df):,} discours | répartition : {pd.Series(src).value_counts().to_dict()}")
df[["source", "nrc_V_mean", "nrc_hit_count_log", "own_V_s", "own_n_s", "own_V_f", "own_n_f", "vader_f"]].head()
""")

md("""
## 3. Étape 1 — Mesure du lexique, corrigée de la négation
Les organisateurs fournissent `nrc_V_mean`, la moyenne de la valence NRC des mots (calculée sur une traduction
anglaise). Les mots qui suivent une négation (« **not** good ») sont comptés à l'envers : leur valence `v` devient
`1 − v`. `n` = nombre de mots reconnus par le lexique.

*Gain mesuré : +0,04 (s04 → s05).*
""")
code("""
from hk import valence_nrc as V
st6 = json.loads(V.ASSET6.read_text())       # paramètres figés de la recette (calculés sans la cible)
share = df["ctx_negation_scope_hit_fraction"].to_numpy(float)
v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(float)
m = df["nrc_V_mean"].to_numpy(float) - 2 * share * (v_neg - 0.5)
n = np.expm1(df["nrc_hit_count_log"].to_numpy(float))
print(f"mesure corrigée : moyenne {m.mean():.3f} | {np.mean(share > 0):.0%} des discours ont un mot dans une négation")
""")

md("""
## 4. Étape 2 — Deuxième mesure pour les discours français
La mesure des organisateurs passe par une traduction, bruitée. Nous mesurons aussi la valence **sur le texte français
d'origine** et nous moyennons les deux, pondérées par leur nombre de mots : deux mesures au bruit indépendant
donnent une estimation plus précise.

*Gain mesuré : +0,04 (s07 → s09).*
""")
code("""
vs, ns = df["own_V_s"].to_numpy(float), df["own_n_s"].to_numpy(float)
ok = FR & np.isfinite(vs) & (ns > 0)
m[ok] = (n[ok] * m[ok] + ns[ok] * vs[ok]) / (n[ok] + ns[ok])
n[ok] = n[ok] + ns[ok]
print(f"{ok.sum():,} discours français combinés | mots reconnus (médiane) : {np.median(n[FR]):.0f}")
""")

md("""
## 5. Étape 3 — Discours anglais : mesure sans politesse ni procédure
« I thank the **hon. Friend** », « the **amendment** »… sont notés positifs par le lexique alors que le propos est
neutre. Pour les discours anglais, nous utilisons notre propre calcul NRC qui ignore ces mots.

*Gain mesuré : fait partie de s10 (+0,04).*
""")
code("""
vf, nf = df["own_V_f"].to_numpy(float), df["own_n_f"].to_numpy(float)
ok = EN & np.isfinite(vf) & (nf > 0)
m[ok], n[ok] = vf[ok], nf[ok]
print(f"{EN.sum():,} discours anglais dans le fichier, dont {ok.sum():,} remplacés par la mesure sans politesse"
      + ("" if EN.any() else " (fichier sans discours anglais : étape sans effet)"))
""")

md(f"""
## 6. Étape 4 — Rétrécissement vers la moyenne
Avec peu de mots reconnus, la moyenne est très bruitée (1 mot change tout). Formule :
`s = (n·m + k·μ) / (n + k)` avec **k = {5}** : un discours de 5 mots compte autant que la moyenne générale μ,
un discours de 100 mots garde presque sa propre mesure.

*Gain mesuré : +0,13 avec le bon calage (s01 → s04).*
""")
code("""
K, mu = V.K6, st6["mu"]
s = (n * m + K * mu) / (n + K)
print(f"k = {K}, μ = {mu:.4f} | écart-type avant {np.nanstd(m):.4f} -> après {np.nanstd(s):.4f}")
""")

md("""
## 7. Étape 5 — Intensifieurs
Après « very », « deeply », « très »… l'écart à la neutralité est amplifié : `s ← s + 0,5 · part_intensifiée · (s − μ)`.
""")
code("""
inten = np.nan_to_num(df["ctx_intensifier_scope_hit_fraction"].to_numpy(float))
s = s + 0.5 * inten * (s - mu)
print(f"{np.mean(inten > 0):.0%} des discours contiennent un intensifieur")
""")

md("""
## 8. Étape 6 — VADER, deuxième instrument pour l'anglais
VADER (NLTK) est un autre lexique noté par des humains, avec des règles (négation, « but », majuscules, « ! »).
Il mesure autre chose que le NRC (corrélation ≈ 0,3) : on l'ajoute avec un poids **1,0** aux discours anglais, en
gardant la moyenne et l'écart-type du bloc anglais.

*Gain mesuré : fait partie de s10 ; le retirer coûte 0,02 (s11).*
""")
code("""
v = df["vader_f"].to_numpy(float)
en = EN & np.isfinite(v)
new = (s[en] - st6["en"][0]) / st6["en"][1] + V.VADER6 * (v[en] - st6["vader"][0]) / st6["vader"][1]
s[en] = (new - st6["new"][0]) / st6["new"][1] * st6["en"][1] + st6["en"][0]
s = np.where(np.isfinite(s), s, st6["s"][0])
z_base = (s - st6["s"][0]) / st6["s"][1]            # score de base standardisé (= recette s13, 0,56)
print(f"score de base standardisé : moyenne {z_base.mean():+.3f}, écart-type {z_base.std():.3f}")
# z_base = (s − moyenne) / écart-type, avec la moyenne et l'écart-type FIGÉS sur tout le jeu de test (4 parlements) :
# la transformation est la même pour tout fichier. Sur un fichier donné, la moyenne n'est donc pas exactement 0
# (négative si le fichier contient surtout des parlements un peu moins positifs que la moyenne). Ce n'est pas une
# valence négative : l'échelle finale [0, 1] est fixée à l'étape 10.
print("par parlement :", {p: round(float(z_base[src == p].mean()), 3) for p in np.unique(src)})
""")

md("""
## 9. Étape 7 — Distillation GloVe (modèle auxiliaire)
Un LightGBM a été entraîné **une fois**, sur 300 000 discours du **train**, à reproduire **notre score de base**
à partir des 50 coordonnées GloVe seules (le sens global du discours). Sa prédiction garde la
part du score expliquée par le sens et lisse le bruit des mots isolés. Elle compte pour **35 %** du score final (étape 8).

*Gain mesuré : +0,02 (s21b → s24). Le modèle est figé dans `hk/assets/valence_distil.joblib`.*
""")
code("""
from hk import valence_distil as D
from hk.preprocess import GLOVE
dst = D.load()
zb = (V.score6(df) - dst["z_base"][0]) / dst["z_base"][1]          # même score de base, standardisé comme à l'entraînement
assert np.allclose(V.score6(df), z_base)                           # contrôle : notre calcul pas à pas = la recette
zd = (dst["model"].predict(df[GLOVE].to_numpy(float)) - dst["z_distil"][0]) / dst["z_distil"][1]
print(f"corrélation score de base / version distillée : {np.corrcoef(zb, zd)[0, 1]:.2f}")
""")

md("""
## 10. Étape 8 — Distillation par le texte (2ᵉ modèle auxiliaire)
Même idée que l'étape 7, avec une autre vue du discours : les **mots du texte d'origine**.

**TF-IDF** (*term frequency – inverse document frequency*) transforme chaque discours en un vecteur de nombres :
une case par mot ou paire de mots du vocabulaire (100 000 termes, ceux présents dans au moins 5 discours). La valeur
d'une case est grande si le terme est **fréquent dans ce discours** (TF, ici en logarithme) mais **rare dans
l'ensemble des discours** (IDF) : « the » ou « de » ne pèsent presque rien, « scandale » ou « remercie » pèsent
beaucoup. Chaque vecteur est ensuite normalisé, pour que la longueur du discours ne compte pas.

**Régression ridge** : une régression linéaire, `score ≈ Σ poids_terme × TF-IDF_terme`, dont les poids sont
**pénalisés** (pénalité α = 3 sur la somme des carrés des poids). Avec 100 000 termes et des termes rares, une
régression ordinaire « apprendrait par cœur » ; la pénalité garde des poids petits et stables. Le modèle est
linéaire, donc lisible : chaque terme a un poids, positif ou négatif (affichés ci-dessous).

**Ce qu'il apprend.** Il n'y a aucune étiquette dans cette tâche : le modèle a été entraîné **une fois**, sur 300 000
discours du **train**, à reproduire **notre score de base** (étapes 1 à 6) à partir des seuls mots. Il retient ce qui,
dans les mots, explique régulièrement notre score sur des centaines de milliers de discours (R² hors échantillon 0,77),
et laisse de côté le bruit propre à chaque discours (un mot mal reconnu, une formule isolée). Les deux distillations
lissent des bruits différents ; score = **30 %** base + **35 %** GloVe + **35 %** texte.

*Gain mesuré : +0,01 (s24 → s26b), alors que s25 (plus de GloVe seul) n'avait rien gagné. Modèle figé dans
`hk/assets/valence_distil_text.joblib`.*
""")
code("""
from hk import valence_distil_text as T
stT = T.load()                                             # vectoriseur TF-IDF + ridge figés (appris sur le train)
X = stT["vectorizer"].transform(df["clean_text"].fillna("").astype(str))   # discours -> vecteur TF-IDF
zt = (stT["model"].predict(X) - stT["z_text"][0]) / stT["z_text"][1]       # ridge -> score distillé, standardisé
assert np.allclose(zt, T.text_distil(df))
terms, w = stT["vectorizer"].get_feature_names_out(), stT["model"].coef_
print(f"{X.shape[1]:,} termes ; poids les plus positifs :", ", ".join(terms[np.argsort(w)[-12:][::-1]]))
print("poids les plus négatifs :", ", ".join(terms[np.argsort(w)[:12]]))
score = 0.3 * zb + 0.35 * zd + 0.35 * zt
assert np.allclose(score, T.score(df, (0.3, 0.35, 0.35)))  # contrôle : = la recette officielle
print(f"corrélations avec le score de base : GloVe {np.corrcoef(zb, zd)[0, 1]:.2f}, texte {np.corrcoef(zb, zt)[0, 1]:.2f}, "
      f"GloVe/texte {np.corrcoef(zd, zt)[0, 1]:.2f}")
""")

md("""
## 11. Étape 9 — Longueur du discours
Notre score était presque indépendant de la longueur du discours dans chaque parlement. Une **sonde** du leaderboard
(s37 : on ajoute la longueur avec un poids +1) a fait tomber le score de 0,61 à 0,31 : la cible est donc plus **élevée
pour les discours courts** (même constat qu'en arousal). La valeur des deux scores donne le poids optimal (−0,36 à
−0,40) ; on retient **−0,35**. Les deux termes sont standardisés **dans chaque parlement**, avec des statistiques
figées (`hk/assets/valence_length.json`). Explication plausible : la cible est une moyenne de morceaux de texte ;
une intervention courte (« Très bien ! », « Bravo ») tient en un seul morceau, souvent marqué, alors qu'un long
discours moyenne beaucoup de passages neutres.

*Gain mesuré : +0,03 (s26b → s38), prévu 0,64–0,66.*
""")
code("""
from hk import valence_length as L
stL = L.load()                                             # moyenne / écart-type figés par parlement
def z_parl(x, stats):                                      # standardisation dans chaque parlement
    mu = np.array([stats.get(p, stats["_all"])[0] for p in src]); sd = np.array([stats.get(p, stats["_all"])[1] for p in src])
    return (x - mu) / sd
t = pd.DataFrame({"r": score, "L": df["log_n_words"].to_numpy(float), "source": src})
score = z_parl(t.r.to_numpy(), stL["r"]) + L.LAM_FINAL * z_parl(t.L.to_numpy(), stL["L"])
assert np.allclose(score, L.score(df, L.LAM_FINAL))       # contrôle : = la recette officielle
print(f"poids de la longueur : {L.LAM_FINAL} | corrélation score / longueur par parlement :",
      {p: round(float(np.corrcoef(score[src == p], t.L[src == p])[0, 1]), 2) for p in np.unique(src)})
""")

md("""
## 12. Étape 10 — Calage par parlement
La CCC pénalise une mauvaise moyenne ou un mauvais écart-type, même si le classement est bon. Chaque parlement reçoit
une **transformation affine fixe** : `prédiction = moyenne_visée + écart-type_visé × (score − moyenne_score) / écart-type_score`,
bornée dans [0, 1]. Les valeurs visées viennent de sondes du leaderboard (autorisées par les organisateurs) ;
la transformation est la même quel que soit le fichier prédit.

*Gain mesuré : +0,02 (s13 → s21b).*
""")
code("""
def affine(x, g):
    x = np.where(np.isfinite(x), x, g["src_mean"])
    return np.clip((x - g["src_mean"]) / g["src_std"] * g["std"] + g["mean"], 0, 1)

pred = affine(score, spec)                                  # échelle globale
for parl, g in spec["group"].items():
    sel = src == parl
    pred[sel] = affine(score[sel], g)
pd.DataFrame({parl: {"moyenne visée": g["mean"], "écart-type visé": g["std"]} for parl, g in spec["group"].items()}).T
""")

md("""
## 13. Contrôles et écriture du fichier
- aucune valeur manquante, valeurs dans [0, 1], un identifiant par ligne ;
- **égalité avec le pipeline officiel** (`hk.unsup.predict_frame`, qui a produit la soumission) ;
- temps total d'exécution.
""")
code("""
out = pd.DataFrame({"id": df["id"].to_numpy(), "valence_chunks_weighted_mean": pred})
assert out["valence_chunks_weighted_mean"].notna().all() and out["valence_chunks_weighted_mean"].between(0, 1).all()
assert out["id"].is_unique

from hk.unsup import predict_frame
official = predict_frame(df, {"valence": spec})["valence_chunks_weighted_mean"].to_numpy()
assert np.allclose(pred, official), "écart avec le pipeline officiel"

out.to_csv(OUTPUT_FILE, index=False, float_format="%.4f")
print(f"OK : {len(out):,} prédictions écrites dans {OUTPUT_FILE} en {time.time() - t_start:.1f} s "
      f"(identiques au pipeline officiel)")
out.describe().loc[["mean", "std", "min", "max"]]
""")

md("""
## Annexe A — Code source des fonctions importées
Tout le code est dans le dépôt ; cette cellule affiche ici même le code des fonctions utilisées ci-dessus (calcul des
mesures NRC, prétraitement, entraînement des deux modèles auxiliaires, statistiques de longueur).
""")
code("""
import inspect
from hk import nrc, preprocess, valence_distil, valence_distil_text, valence_length
for f in (nrc.speech_scores, preprocess.add_own_nrc, valence_distil._train_frame, valence_distil.fit,
          valence_distil_text.fit, valence_length.fit):
    print(f"# ===== {f.__module__}.{f.__name__}  ({inspect.getsourcefile(f).split('Hickathon2026/')[-1]}) =====")
    print(inspect.getsource(f))
""")

md("""
## Annexe B — Réentraîner les modèles auxiliaires (vérification)
Les modèles des étapes 7 et 8 sont figés dans `hk/assets/`. Mettre `RETRAIN = True` les réentraîne **de zéro** sur
le train (≈ 5 à 10 min, données `data/parquet/x_train_final*.parquet`), avec la même graine, dans un dossier
temporaire, puis compare leurs prédictions à celles des modèles figés : on vérifie ainsi qu'ils ont été produits par
le code de l'annexe A, à partir du train et de notre score, et de rien d'autre.
""")
code("""
RETRAIN = False
if RETRAIN:
    import tempfile, shutil
    from hk import valence_distil as D, valence_distil_text as T
    tmp = Path(tempfile.mkdtemp())
    frozen = {"glove": D.load()["model"].predict(df[GLOVE].to_numpy(float)), "texte": T.text_distil(df)}
    old = D.ASSET, T.ASSET
    D.ASSET, T.ASSET = tmp / "g.joblib", tmp / "t.joblib"
    try:
        D.fit(); T.fit()
        D.load.cache_clear(); T.load.cache_clear()
        new = {"glove": D.load()["model"].predict(df[GLOVE].to_numpy(float)), "texte": T.text_distil(df)}
        for k in frozen:
            print(f"modèle {k} : corrélation réentraîné / figé = {np.corrcoef(frozen[k], new[k])[0, 1]:.4f}")
    finally:
        D.ASSET, T.ASSET = old; D.load.cache_clear(); T.load.cache_clear(); shutil.rmtree(tmp)
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "hickathon", "display_name": "Hickathon (.venv)", "language": "python"}
path = ROOT / "valence_pipeline.ipynb"
nbf.write(nb, path)
print(f"==> {path}")
