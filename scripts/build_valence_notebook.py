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
pré-entraîné ; les deux modèles entraînés (étapes 7 et 8, de zéro, sur le train) apprennent **notre propre score** à partir des GloVe fournis, jamais la cible (autorisé par écrit
par les organisateurs).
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

INPUT_FILE = "logs/test10k.csv"          # fichier à prédire (chemin relatif au projet, ou absolu)
OUTPUT_FILE = "predictions_valence.csv"  # fichier de sortie
SPEC_NAME = "s38_valence_short"             # recette et calage figés de la soumission finale

import os
ROOT = Path.cwd()
while not (ROOT / "hk").exists() and ROOT != ROOT.parent:   # le notebook peut être lancé depuis un sous-dossier
    ROOT = ROOT.parent
os.chdir(ROOT)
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

Le prétraitement ne garde pas le texte brut : on le réattache depuis le fichier d'entrée (il sert à l'étape 8).
""")
code("""
from hk.data import _prepared
df = _prepared(INPUT_FILE)
from hk.data import _read
df = df.assign(clean_text=_read(INPUT_FILE, usecols=["id", "clean_text"]).set_index("id")["clean_text"].reindex(df["id"]).to_numpy())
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
print(f"{ok.sum():,} discours anglais remplacés par la mesure sans politesse")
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
print(f"score de base : moyenne {z_base.mean():+.3f}, écart-type {z_base.std():.3f}")
""")

md("""
## 9. Étape 7 — Distillation GloVe (modèle auxiliaire)
Un LightGBM a été entraîné **une fois**, sur 300 000 discours du **train**, à reproduire **notre score de base**
à partir des 50 coordonnées GloVe seules (le sens global du discours). Il ne voit jamais la cible. Sa prédiction garde la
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
Même idée que l'étape 7, avec une autre vue du discours : les **mots du texte d'origine**. Un TF-IDF (mots et paires
de mots, 100 000 termes) suivi d'une régression ridge a été entraîné **une fois**, de zéro, sur les 300 000 mêmes
discours du **train**, à reproduire notre score de base (R² hors échantillon 0,77). Jamais la cible.
Les deux distillations lissent des bruits différents ; score final = **30 %** base + **35 %** GloVe + **35 %** texte.

*Gain mesuré : +0,01 (s24 → s26b), alors que s25 (plus de GloVe seul) n'avait rien gagné. Modèle figé dans
`hk/assets/valence_distil_text.joblib`.*
""")
code("""
from hk import valence_distil_text as T
zt = T.text_distil(df)                                     # texte -> score distillé, standardisé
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
from hk.arousal_composite import _within_source
stL = L.load()
t = pd.DataFrame({"r": score, "L": df["log_n_words"].to_numpy(float), "source": src})
score = _within_source(t, "r", stL["r"]) + L.LAM_FINAL * _within_source(t, "L", stL["L"])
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

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "hickathon", "display_name": "Hickathon (.venv)", "language": "python"}
path = ROOT / "valence_pipeline.ipynb"
nbf.write(nb, path)
print(f"==> {path}")
