---
name: baseline
description: Établit une baseline solide et calibrée dans la première heure — CV LightGBM, modèle final, assessment, première soumission de calibration.
disable-model-invocation: true
---

Baseline.

1. `python -m hk.run cv --model lgbm --nrows 200000 --notes "baseline sample"` pour vérifier que tout tourne, puis en complet en tâche de fond (`nohup ... > logs/baseline.log 2>&1 &`).
2. Pendant ce temps, lance le `validation-guardian` sur l'importance des variables du run échantillonné pour repérer d'éventuelles fuites.
3. Quand le run complet est fini : `python -m hk.run submit --exp <id>` et rappelle-moi d'uploader le fichier, puis `record` avec le score LB. C'est la soumission de calibration CV↔LB (1/10).
4. `python -m hk.run fit-full --model lgbm` puis `python -m hk.run assess --model-file artifacts/models/lgbm_base.joblib` pour garantir dès maintenant un livrable exécutable.
5. Lance en tâche de fond `cv --model cat` et `cv --model xgb` (diversité pour le blend) et un `tune --model lgbm --trials 40` pour la nuit si le temps de calcul le permet.
6. Mets à jour `STATE.md` (meilleure CV, LB, prochaines étapes).
