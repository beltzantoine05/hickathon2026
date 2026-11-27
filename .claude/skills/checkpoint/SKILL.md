---
name: checkpoint
description: Point d'étape toutes les 3 heures — avancement des deux tâches et des livrables vs le planning, arbitrages, priorités par personne.
disable-model-invocation: true
argument-hint: "[retours de l'équipe]"
---

Checkpoint. Retours de l'équipe : $ARGUMENTS

1. Lis `STATE.md`, `python -m hk.run status --top 5`, `git log --oneline -10`.
2. Temps restant avant dimanche 16h, et position par rapport aux jalons de `STATE.md`.
3. Verdict en une ligne pour chaque volet : leaderboard, business, rapport, vidéo, code assessment.
4. Si un volet est en retard, arbitre : en général, au-delà de samedi soir, chaque heure investie dans le rapport et la vidéo rapporte plus de prix qu'une heure de tuning.
5. Mets à jour `STATE.md` et donne les 3 priorités de chaque membre jusqu'au prochain checkpoint.
6. Termine par `/compact` si la conversation est longue.
