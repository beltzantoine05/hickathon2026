# Section du rapport scientifique : comment valider une idée sans étiquettes

*Brouillon pour le rapport (partie « Démarche scientifique »). Figure : `report/comparator.png`.
Chiffres traçables : `eda/comparator_pairs.py` → `artifacts/reports/comparator_pairs.csv`, `eda/rechallenge_abandoned.py`
→ `artifacts/reports/rechallenge_abandoned.csv`.*

## Le problème
La tâche est **non supervisée** : on n'a pas d'étiquettes, donc pas de validation croisée. Le seul juge est le
leaderboard, avec trois limites : **24 soumissions** par cible pour tout le week-end, des scores **arrondis à 0,01**,
et une CCC qui mélange la qualité du classement et l'échelle. Toute notre stratégie repose donc sur une question :
*cette nouvelle idée vaut-elle une soumission, et que nous apprend son score ?* Pour y répondre, on compare chaque
candidat aux soumissions déjà notées.

## Trois outils, deux corrections
1. **Séparer l'échelle du classement.** CCC = corrélation × facteur d'échelle. On fige l'échelle d'une soumission à
   l'autre, si bien que le rapport de deux scores donne le rapport de leurs corrélations avec la cible. On en tire une
   **corrélation implicite** pour chaque recette notée.
2. **La projection.** Elle combine les corrélations implicites des recettes déjà notées pour prédire le score d'un
   nouveau candidat. Elle s'est montrée fiable sur les combinaisons de recettes connues (s07 prévu 0,47, obtenu 0,46 ;
   s21b prévu 0,584, obtenu 0,58). **Première correction** : elle ne voit pas l'information nouvelle. La distillation
   GloVe (s24) était prévue à −0,002 et a obtenu **+0,02**, parce qu'elle retire un bruit commun à toutes nos recettes
   passées, donc absent de la base qui sert à projeter.
3. **Le seuil de Spearman**, notre règle de tri initiale. Un candidat dont la corrélation de Spearman avec la meilleure
   soumission dépassait 0,98 était jugé « invisible » sur le leaderboard, et donc pas soumis. **Seconde correction** :
   cette règle est fausse. Le Spearman mesure la ressemblance de deux prédictions, pas le fait que leur différence aille
   vers la cible. Dans nos propres données, sur les six paires de soumissions dont le Spearman était d'au moins 0,98,
   cinq ont bougé, et trois l'ont fait de 0,02 à 0,04 (s07→s09 : +0,04 ; s10→s11 : −0,02).

## Le comparateur retenu : taille du changement × efficacité
- **Taille du changement** entre deux prédictions standardisées : d = √(2(1 − r)), où r est leur corrélation. C'est la
  distance entre deux classements. L'écart de corrélation avec la cible est mathématiquement borné par d.
- **Efficacité** = variation du score / d, mesurée sur nos **13 paires de soumissions de même calage** (figure) : de
  **−0,13** (s10→s11, liste de politesse étendue) à **+0,19** (s07→s09, deuxième mesure sur le texte français).
  La médiane des gains vaut +0,08.
- **Règle de décision.** On calcule le mouvement possible d × [−0,13 ; +0,19]. Si d < 0,07, le mouvement reste
  inférieur à l'arrondi du leaderboard : le candidat n'est pas soumis, car son score ne nous apprendrait rien. Au-delà,
  on ne soumet que si une raison indépendante laisse attendre une **direction positive** : une information nouvelle,
  ou une analogie mesurée sur l'arousal.

## Ce que le comparateur a changé
- Il a validé **s26b** : une deuxième vue distillée, le texte. Avec d = 0,20, son mouvement possible allait de −0,03 à
  +0,04, et la direction était nouvelle. Résultat : **0,61**, notre record. À l'inverse, s25 renforçait la même
  direction que s24 (d = 0,14) et n'a rien gagné, ce qui montre qu'une direction déjà exploitée sature.
- **Réexamen de toutes les idées abandonnées, appliquées une à une sur s26b** (15 variantes) :

| Idée abandonnée | d | Mouvement possible | Verdict |
|---|---|---|---|
| Poids de la base mis à 0 (distillations seules) | 0,17 | −0,02 / +0,03 | **testé (s33) : 0,59, soit −0,02**, dans la fourchette prévue |
| Mesure française : la nôtre seule | 0,12 | −0,02 / +0,02 | direction négative attendue (s09 : +0,04 en l'ajoutant) |
| VADER anglais retiré | 0,11 | −0,02 / +0,02 | direction négative (réglage s13) |
| Prior lex_glove réintroduit | 0,11 | −0,02 / +0,02 | redondant avec la distillation GloVe |
| Lissage par séance (nouveau) | 0,08 | ±0,01 | signal faible (r ≈ 0,1) et dépend du lot prédit |
| k = 3 ou 11, VADER ×2, politesse C+, intensifieurs, poids 1/3 | 0,01–0,05 | < ±0,01 | invisible |

  **Conclusion** : sur s26b, aucune idée abandonnée ne peut dépasser ±0,03. La seule dont la fourchette atteignait
  +0,03 a été soumise (s33, la finale étant cochée à part, le test ne coûtait rien). Elle a perdu 0,02, soit une
  efficacité de −0,115 : le résultat est resté **dans la fourchette annoncée avant de soumettre**, ce qui valide le
  comparateur hors de l'échantillon qui a servi à l'étalonner. Le score de base garde donc une information propre que
  les distillations ne reproduisent pas (corrélation 0,78 et 0,86 avec elles). Contrairement à l'arousal, où retirer la
  base ne changeait rien, il faut la garder. Pour les autres idées, la direction attendue est négative ou nulle et le
  mouvement reste sous l'arrondi : on ne les soumet pas, c'est aussi un choix de **frugalité**.

## Quand le comparateur ne suffit plus : la sonde
Le comparateur dit **combien** un changement peut bouger le score, pas **dans quel sens**. Pour une direction
nouvelle et inconnue, on pose donc la question directement au leaderboard avec une **sonde** : un gros changement
volontaire, à calage identique, dont le score se lit par une grille de lecture fixée avant de soumettre. Avec le même
calage, CCC_sonde / CCC_référence = (ρ0 + ρL) / (ρ0·√(2 + 2c)), où c est la corrélation, connue, entre notre score et
la nouvelle variable. Ce rapport donne la corrélation ρL de la variable avec la cible, **sans connaître l'échelle de la
cible**, puis le poids optimal.
- **Longueur du discours** (idée venue de l'arousal, où la sonde s35 avait révélé l'effet, puis s36 l'avait confirmé à
  0,58 pour 0,585 prévu). En valence, la sonde s37 (+1 fois la longueur) est tombée à 0,31 : les discours **courts**
  sont plus positifs. Le calcul a donné un poids optimal de −0,36 à −0,40 et un score attendu de 0,64 à 0,66.
  **s38 (poids −0,35) : 0,64**, notre record final. Deux soumissions ont suffi : une pour la question, une pour la réponse.
- C'est le complément du comparateur : le comparateur trie les idées à petite taille (inutile de les soumettre), et
  la sonde mesure en une soumission une direction nouvelle de grande taille.

## Limites (à dire au jury)
- Le comparateur donne la **taille** d'un mouvement possible, pas son **sens**. Le sens vient du raisonnement et des
  analogies, pas de l'outil.
- L'efficacité est estimée sur 13 paires. Chaque estimation porte un bruit d'arrondi de ±0,007/d, soit environ ±0,03
  à 0,05 pour les petites paires.
- Les variantes appliquées à la base gardent les distillations figées, ce qui dilue leur effet (la base ne pèse que
  30 %). Réentraîner les distillations sur une base modifiée agrandirait d, mais sans fournir de direction.
