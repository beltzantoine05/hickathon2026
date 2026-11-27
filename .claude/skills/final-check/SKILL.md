---
name: final-check
description: Vérification finale avant la deadline de dimanche 16h — soumissions finales, code assessment, rapport, vidéo, dépôt sur HFactory.
disable-model-invocation: true
---

Vérification finale.

1. Leaderboard : délègue au `ml-strategist` le choix de la ou des soumissions finales (robustesse > meilleur LB public) et au `validation-guardian` leur contrôle.
2. Code : délègue au `code-reviewer`. `python -m hk.run fit-full` sur la config finale, puis `python -m hk.run assess --model-file <final>` doit passer. Prépare la commande exacte pour l'assessment de 16h.
3. Rapport : PDF ≤ 4 pages, sections obligatoires, nom de l'équipe.
4. Vidéo : ≤ 3 min, une prise, une slide sans animation, fichier lisible.
5. Dépôt : code (.py/.ipynb), PDF et vidéo via le formulaire HFactory ; prédictions dans la section Leaderboard.
6. Rends une checklist cochée / non cochée avec, pour chaque point manquant, qui s'en charge et le temps estimé.
