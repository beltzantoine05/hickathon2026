---
name: next
description: Boucle d'amélioration sans étiquettes — formuler des scores composites argumentés, les comparer sans cible, choisir l'hypothèse qui mérite une soumission.
disable-model-invocation: true
argument-hint: "[idée ou contrainte de temps, optionnel]"
---

Itération d'amélioration (pas de y_train ; CCC = corrélation × facteur de biais moyenne/écart-type). Contexte : $ARGUMENTS

1. Relis l'historique : `python -m hk.unsup status` et les décisions de `STATE.md`. Qu'a appris chaque soumission (échelle ? corrélation ?).
2. Délègue au `ml-strategist` 3 à 5 hypothèses de recettes, chacune justifiée par un mécanisme (comment la cible est probablement produite, quel signal elle capte) et non par un essai au hasard. Leviers : (a) corrélation : combinaisons des familles A/B/D/F/G/H, corrections négation/intensifieurs, axe GloVe ; (b) calage : moyenne/écart-type cibles.
3. Implémente les recettes retenues dans `RECIPES` de `hk/unsup.py` (fonctions ligne à ligne, sans état ; stats figées uniquement via `hk.preprocess`). Une hypothèse = une recette nommée.
4. Compare-les sans cible : `python -m hk.unsup compare --target <valence|arousal>`. Écarte une recette trop corrélée (Spearman > 0,98) à une recette déjà soumise : elle n'apprendrait rien.
5. Présente-moi en 5 lignes : recette, hypothèse, ce qu'un bon ou un mauvais score nous apprendrait. Propose `/submit` pour la plus informative.
6. Mets à jour `STATE.md`.
