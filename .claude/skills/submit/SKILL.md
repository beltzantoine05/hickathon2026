---
name: submit
description: Décide si une expérience ou un blend mérite l'une des 10 soumissions, le vérifie et prépare le fichier.
disable-model-invocation: true
argument-hint: "[exp_id, optionnel]"
---

Candidat à la soumission : $ARGUMENTS (sinon la meilleure expérience de `python -m hk.run status`).

1. Budget : combien de soumissions restent, combien de temps avant la deadline ? Règle : garder au moins 2 soumissions pour dimanche.
2. Gain : écart de CV avec la meilleure soumission précédente, comparé au bruit (cv_std). Si le gain est dans le bruit, recommande d'attendre et dis pourquoi.
3. Si plusieurs bons modèles existent, propose d'abord un blend : `python -m hk.run blend --exps ... --method hill`.
4. Délègue au `validation-guardian` le contrôle du candidat.
5. Si OK : `python -m hk.run submit --exp <id>`, donne-moi le chemin du fichier à uploader, puis après mon retour du score : `python -m hk.run record --exp <id> --lb <score>` et analyse CV ↔ LB en une phrase.
