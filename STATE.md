# STATE — journal de bord (mis à jour par l'agent)

**Deadline livrables : dimanche 29 nov. 16h (règlement : 18h, viser 16h)** | **Soumissions : 0/10** | Dernière mise à jour : ven. 27 nov. soir (/kickoff)

## Tâche 1 — prédiction (valence + arousal, régression, 2 cibles)
- Métrique : [À CONFIRMER] | Meilleure CV : — | Meilleur LB : —
- ⚠ **BLOQUANT : cibles d'entraînement absentes de `data/`** → demander sur Discord / HFactory (y_train ? colonnes dans un autre fichier ?).
- Contraintes : pas de modèle pré-entraîné, pas d'AutoML ; GBDT sur 214 features précalculées + features texte maison (TF-IDF/n-grammes entraînés sur le train, ex. ridge/SVD from scratch).
- Hypothèses à tester (par gain/coût) : 1) LightGBM sur les 214 features + source/année ; 2) TF-IDF → ridge (OOF) → stacké dans le GBDT ; 3) un modèle par source vs global ; 4) multi-sortie : arousal prédit avec valence OOF ; 5) blend lgbm/xgb/cat.
- CV : kfold (test = tirage aléatoire, mêmes dates). Surveiller les quasi-doublons de discours (même séance) : tester un `group` par (source, date) pour mesurer l'optimisme.
- Pipeline mono-cible : lancer 2 runs (valence, arousal) ou adapter `hk/` pour 2 sorties.

## Tâche 2 — innovation / startup
- Problématique : à choisir sam. matin parmi 5 pistes (candidats forts : #3 émotionnalité robuste et explicable, #2 comparaison parlements avec Italie fournie, #1 thèmes). Maquette cliquable .html obligatoire.
- Insights à produire : à partir du modèle + SHAP + x_Italia + dictionnaire thématique.
- Proposition de valeur : —

## Livrables (4)
| Livrable | Responsable | Statut |
|---|---|---|
| Code propre + assess OK (10k lignes) | | |
| Dossier démarche (limites/biais, équipe, valorisation) | | |
| Maquette cliquable (.html / Figma) | | |
| Vidéo 2:30–3:00 sans montage + slide | | |

## Planning
- Ven. soir : obtenir les cibles, profil, baseline LightGBM, 1re soumission de calibration, entraînements de nuit.
- Sam. matin : features texte + choix de la problématique business, début maquette.
- Sam. soir : modèle quasi final, plan du dossier, script vidéo.
- Dim. matin : blend final, dossier fini, vidéo tournée avant 13h, maquette en ligne.
- Dim. 14h-16h : final-check, soumissions finales, dépôt HFactory. 16h-17h assessment.
- Lun. 18h30 : pitch live (si finaliste).

## Questions pour les organisateurs (Discord)
1. Où sont les cibles d'entraînement ? 2. Métrique exacte et pondération valence/arousal ? 3. Quelle soumission compte (dernière/meilleure/choisie), split public/privé ? 4. Deadline : 16h ou 18h ? 5. Machine de l'assessment (CPU/GPU) et accès GPU HFactory ? 6. Dossier : « 2 pages + 1 white book » ou 4 pages ? Langue du dossier et de la vidéo ? 7. Optuna/tuning autorisé (liste AutoML complète) ? 8. Colonnes `date`/`source` utilisables ? Pourquoi les familles E/I du dictionnaire sont absentes ? 9. Vox Populi et les 10 thèmes : où sont-ils ?

## Décisions (heure — décision — pourquoi)
- ven. 27 nov. — Modalité = texte + tabulaire ; pas de pipeline images — le sujet est textuel.
- ven. 27 nov. — Config `hk` remplie (cible valence par défaut) ; clean_text et date exclus du GBDT — pas de modèle pré-entraîné autorisé, texte traité à part.

- sam. 28 nov. — **Split train/test groupé par texte identique** (0 % des textes du test présents dans le train, alors que le train contient 25–36 % de doublons exacts en FR : « Quel est l'avis du Gouvernement ? »…). → **CV = GroupKFold sur le hash du texte normalisé**, sinon la CV sera trop optimiste (mémorisation des formules répétées). Conséquence : le test contient moins de discours courts en FR (33,6 % contre 37,6 % < 10 mots à l'AN), d'où une dérive train/test visible dans toutes les familles pour AN/Sénat (KS 0,03–0,07), faible pour UK/US.
- sam. 28 nov. — Données converties en parquet (`data/*.parquet`, texte dans `*_text.parquet`) : `python eda/to_parquet.py`. EDA A/D : `eda/family_A_D.py` → `artifacts/reports/eda_A_D.md`.
- sam. 28 nov. — **Famille D gardée brute (50 col.)** : sur cible substitut nrc_V_mean, R² LightGBM GroupKFold = 0,674 brut, 0,635 ACP20, 0,504 ACP10, 0,305 KMeans k=100 (étiquette), 0,48 distances k=20 (`eda/d_reduction_test.py`). Clustering réservé à la tâche 2 (thèmes). Repli si le temps de calcul pose problème : ACP 20 (−0,04 R²).
- sam. 28 nov. — Prétraitement `hk/preprocess.py` (stats sans cible figées dans `artifacts/preprocess/text_stats.joblib`, `python -m hk.preprocess`) + feature sets `A`, `D`, `AD` dans `hk/features.py`. Config : parquet, `CV="group"` sur `text_group`. 10k lignes façon assessment : 0,5 s, 0 NaN.
- sam. 28 nov. — **`dup_count` exclu du modèle** : agit comme un identifiant de texte, dégrade la CV groupée (R² proxy arousal 0,397 → 0,359 ; même `is_repeated` −0,002). fe_A (sans dup) ≈ neutre sur proxy (0,390 vs 0,397) → à juger avec la vraie cible.
- sam. 28 nov. 11h30 — **HFactory** : 2 leaderboards séparés (Valence, Arousal), **10 soumissions chacun**, fin dim. 29 nov. 16h. Classement intermédiaire sur un sous-ensemble ; final sur un autre sous-ensemble (split public/privé). Guidelines vides, métrique non affichée (score croissant = mieux). `y_test_sample_*.csv` = gabarits à zéro identiques à `y_test_zero.csv` (pas d'étiquettes). LB à 11h30 : Valence top 0,43 (Group 8), puis 0,35 / 0,32 ; **groupe de 6 équipes à 0,27** ; Arousal top 0,52 (Group 8), puis 0,21 / 0,16 ; **groupe de 6 équipes à 0,13**. Ce sont les mêmes équipes aux deux paliers → probablement la baseline évidente (nrc_V_mean / nrc_A_mean).
- sam. 28 nov. midi — **Réponses mentors** : (1) E/I retirées volontairement (peu utiles) ; (2) **pas de y_train, tâche non supervisée** ; (3) **métrique = CCC de Lin**. `hk/metrics.py` : `ccc` ajouté, `METRIC="ccc"`. CCC = corrélation × facteur de biais → deux leviers : bien classer les discours (corrélation) ET caler moyenne/écart-type sur ceux de la cible. Stats test : nrc_V_mean μ=0,564 σ=0,074 ; nrc_A_mean μ=0,459 σ=0,057.
- sam. 28 nov. midi — Discord : cible dans **[0,1]** (même intervalle que NRC VAD v1). Discours ≤ 441 mots (p50 = 37) → 1 à quelques morceaux par discours. Si la cible était le lexique NRC par morceaux, elle serait quasi identique à nrc_V_mean et la baseline ferait bien plus que 0,27. **Hypothèse de travail : la cible vient d'un autre évaluateur (probablement un modèle appliqué par morceaux), le lexique n'est qu'un indicateur partiel.** → priorité au levier « corrélation » (combiner A/B/D/F/G/H), puis calage moyenne/écart-type.

## Répartition de l'équipe (à ajuster quand les profils seront connus)
2 ML (valence / arousal + features texte) · 1 data-insights (pont modèle ↔ business, Italie, thèmes) · 1 business lead (problématique, maquette) · 1 rédaction du dossier · 1 pitch + vidéo + design.
