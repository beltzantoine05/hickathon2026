---
name: next
description: Boucle d'amélioration du score — le ml-strategist propose les prochaines expériences, le ml-engineer les implémente et les lance, puis on met à jour l'état.
disable-model-invocation: true
argument-hint: "[idée ou contrainte de temps, optionnel]"
---

Itération d'amélioration. Contexte : $ARGUMENTS

1. Délègue au `ml-strategist` : diagnostic et 3 à 6 expériences priorisées (prends en compte l'idée fournie ci-dessus s'il y en a une).
2. Présente-moi le tableau en 5 lignes et lance directement la première expérience (sauf si elle prend plus de 30 min : demande d'abord).
3. Délègue l'implémentation et l'exécution au `ml-engineer` ; les runs longs tournent en tâche de fond pendant qu'on prépare l'expérience suivante.
4. Quand des résultats arrivent : `python -m hk.run status --top 8`, conclusion en une phrase par expérience, mise à jour de `STATE.md`.
5. Si un nouveau meilleur score dépasse nettement le bruit, propose `/submit`.
