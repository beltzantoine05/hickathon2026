---
name: baseline
description: Baseline sans étiquettes (pas de y_train, métrique CCC) — soumission de calibration du lexique brut, journalisation, contrôle du chemin d'inférence live.
disable-model-invocation: true
---

Baseline (tâche NON SUPERVISÉE : aucune cible d'entraînement ; les deux leaderboards HFactory en CCC de Lin sont le seul retour, 10 soumissions chacun).

1. Vérifie les recettes : `python -m hk.unsup list`, puis `python -m hk.unsup compare --target valence` et `--target arousal` (moyenne, écart-type, corrélations sur le test).
2. Fabrique la soumission de calibration : `python -m hk.unsup make --valence nrc_raw --arousal nrc_raw --name s01_nrc_raw --notes "calibration : lexique brut"`. Donne-moi le chemin du fichier : je l'uploade sur LES DEUX leaderboards (même fichier, deux colonnes). Ne soumets jamais toi-même.
3. Après mon retour des scores : `python -m hk.unsup record --name s01_nrc_raw --valence-lb <v> --arousal-lb <a>`. Si on obtient le plateau attendu (0,27 / 0,13), l'hypothèse « baseline = lexique brut » est confirmée.
4. Contrôle du livrable : `python -m hk.unsup predict --name s01_nrc_raw --file sample_x_test.csv --out logs/assess_preds.csv` doit tourner sur les 10 000 lignes (prétraitement + score).
5. Mets à jour `STATE.md` : scores LB, interprétation (échelle vs corrélation), prochaine hypothèse.
