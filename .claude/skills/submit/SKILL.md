---
name: submit
description: Décide si une recette mérite une des 10 soumissions par leaderboard (CCC, sans étiquettes), prépare le fichier, journalise le score.
disable-model-invocation: true
argument-hint: "[recette valence, recette arousal, échelle, optionnel]"
---

Candidat : $ARGUMENTS

1. Budget : `python -m hk.unsup status`. Combien de soumissions restent par leaderboard, combien de temps avant dimanche 16h ? Garde au moins 2 soumissions par leaderboard pour dimanche (choix final).
2. Valeur d'information : que nous apprendra ce score ? Refuse une soumission qui ne teste pas d'hypothèse claire ou qui est quasi identique (Spearman > 0,98) à une soumission déjà faite. Les scores LB ne sont affichés qu'à 2 décimales : un écart < 0,01 est invisible.
3. Règlement (réponse des mentors) : **toute soumission doit avoir vocation à être finale**. Refuse une sonde (échelle choisie pour mesurer le LB, transformation dégénérée). La candidate doit être notre meilleur modèle du moment, avec une recette et une échelle justifiées par un raisonnement écrit dans `--notes`.
4. Si OK : `python -m hk.unsup make --valence <r> --arousal <r> [--v-scale M,S] [--a-scale M,S] --name sNN_<court> --notes "<hypothèse>"`. Donne-moi le chemin : j'uploade le même fichier sur les deux leaderboards. Ne soumets jamais toi-même.
5. À mon retour : `python -m hk.unsup record --name sNN_<court> --valence-lb <v> --arousal-lb <a>`, puis conclusion en une phrase par cible et mise à jour de `STATE.md`.
