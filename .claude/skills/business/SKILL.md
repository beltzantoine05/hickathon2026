---
name: business
description: Construit ou révise la startup issue des données — insights, choix de la problématique, proposition de valeur, modèle économique — puis la fait challenger par le jury simulé.
disable-model-invocation: true
argument-hint: "[idées de l'équipe, optionnel]"
---

Volet startup. Idées de l'équipe : $ARGUMENTS

1. Si les insights manquent, délègue au `data-scout` : 5 insights chiffrés et robustes en lien avec les problématiques imposées, avec graphiques dans `artifacts/figures/`. Lance aussi `python -m hk.run explain` pour les variables les plus influentes.
2. Délègue au `business-strategist` la construction de la startup à partir de ces insights (et des idées de l'équipe).
3. Délègue au `judge` l'évaluation de la proposition.
4. Synthèse : la startup en 5 lignes, les 3 critiques du jury et comment on y répond. Mets à jour la partie « Tâche 2 » de `STATE.md`.
5. Écris un brief d'une page dans `business/brief.md` que les membres business de l'équipe peuvent utiliser directement (dans claude.ai si besoin).
