---
name: kickoff
description: À lancer dès la sortie du sujet. Ingère le sujet, les règles et les données, met à jour BRIEF.md et hk/config.py, lance le profil des données et propose le plan du week-end et la répartition de l'équipe.
disable-model-invocation: true
argument-hint: "[sujet, règles, chemins des fichiers ou texte collé]"
---

Sortie du sujet. Éléments fournis : $ARGUMENTS

1. Lis les éléments fournis (student guide, slides d'ouverture, dictionnaire des variables, fichiers dans `data/`). Pour les gros fichiers de données, ne lis que les en-têtes via un court script.
2. Mets à jour `BRIEF.md` : remplace chaque [À CONFIRMER] par l'info 2026 ou garde-le si elle reste inconnue ; remplis Sujet, Tâches, métrique, problématiques business, deadlines exactes.
3. **Identifie la modalité des données** (tabulaire, images, images + tableau, texte) et note-la dans `BRIEF.md`. Si des images sont présentes : lis `reference/IMAGES.md`, renseigne `IMAGE_DIR` / `IMAGE_COL`, lance `python -m hk.run image-profile`, vérifie que `requirements-images.txt` est installé et qu'un GPU est accessible (HFactory), puis lance `python -m hk.run embed` en tâche de fond dès que possible.
4. Remplis `hk/config.py` (fichiers, ID_COL, TARGET, TASK, METRIC, SUB_FORMAT, CV, GROUP_COL). Vérifie avec `python -m hk.run profile --nrows 100000 2>&1 | tail -n 60`.
5. Délègue au `data-scout` une première analyse (fuites, groupes, codes spéciaux) et ajuste la config (DROP_COLS, CV) en conséquence.
6. Liste les questions à poser aux organisateurs sur Discord si les réponses manquent : quelle soumission compte au final, split public/privé, format exact du CSV, accès GPU et machine utilisée pour l'assessment (CPU ou GPU ?), langue du rapport, langue de la vidéo, crédits GPU, colonnes interdites.
7. Propose dans `STATE.md` : le planning jusqu'à dimanche 16h (jalons ci-dessous), et une répartition des 6 membres selon les profils indiqués (par défaut : 2 ML, 1 data-insights qui fait le pont, 1 business lead, 1 rédaction du rapport, 1 pitch et design).
   - Vendredi soir : profil, baseline, 1re soumission de calibration, entraînements de nuit.
   - Samedi matin : features + choix de la problématique business.
   - Samedi soir : modèle quasi final, plan du rapport, script du pitch.
   - Dimanche matin : blend final, rapport fini, vidéo tournée avant 13h.
   - Dimanche 14h-16h : final-check, soumissions finales, dépôt.
8. Résume en 8 lignes maximum ce qui compte le plus pour gagner cette édition.
