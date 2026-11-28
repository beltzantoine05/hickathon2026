# BRIEF — Hi!ckathon #7 (2026) — mis à jour par /kickoff (27 nov. 2026)

## Calendrier (sources : Reglement 2026, Welcome doc, slides d'ouverture)
- Vendredi 27 nov. : cérémonie 18h30, sujet 20h. Concours officiel 27 nov. 18h → 30 nov. 23h, **sur site obligatoire (ENSTA)**.
- Samedi 28 : sprint, coaching technique (conseils, pas de code).
- **Dimanche 29 nov. 16h : retour des livrables + code assessment 16h-17h** (slides). ⚠ Le règlement (art. 8) dit « avant 18h » : **viser 16h**, confirmer sur Discord.
- Dimanche ~20h : jury de présélection → 12 équipes finalistes. Lundi 30 nov. 18h30 : pitch live (3 min) + prix (annonce ~20h).

## Sujet : AI & Democracy — discours parlementaires et émotionnalité
- Données (`data/`) : **texte + 216 variables numériques précalculées** (« companion measures »). Modalité : **TEXTE + tableau** (pas d'images).
  - `x_train_final.csv` 869 896 lignes (2 Go, colonne `clean_text`), `x_test_final.csv` 372 812 lignes, ids disjoints (train 0..869895, test 869896..1242707).
  - Sources (4, parfaitement équilibrées) : `assemblee`, `senat`, `uk_commons`, `us_congress`. Dates 1988→2026 (médiane 2011), mêmes plages train/test → **test = tirage aléatoire**, pas un split temporel.
  - `x_Italia.csv` 438 394 lignes, sans id ni source ni cible (comparaison internationale, tâche 2). `sample_x_test.csv` : 10 000 lignes (= format de l'assessment).
  - Familles de variables (dictionnaire `dictionnaries/Features_dictionary_EN_FR.xlsx`, 342 prévues, 214 présentes) : A longueur/style (29), B lexique NRC (32), D GloVe moyennés (50), F pronoms natifs (37), G pronoms EN (38), H contexte valence/arousal (28). **Les familles E (tfidf_svd) et I (char_tfidf_svd) du dictionnaire sont absentes** des fichiers (128 colonnes).
  - **Lecture du dictionnaire** : A et F sont calculées sur le texte en **langue d'origine** ; B, D, E, G, H et I sur une **traduction anglaise (`text_en`) qui n'est pas fournie**. B (moyenne, quantiles, etc. des scores NRC VAD par mot) et H (interactions valence × arousal, négation, intensifieurs, position) sont les plus proches de la cible, qui serait un score NRC VAD calculé par morceaux puis moyenné avec des poids (`*_chunks_weighted_mean`). Il n'y a pas de famille C : c'est peut-être celle de la cible. Les familles E et I (TF-IDF ajusté sur le train, puis SVD) ont été retirées volontairement par les organisateurs car peu utiles (confirmé mentors) ; on peut les recalculer sur `clean_text`, mais dans la langue d'origine.
  - `dictionnaire_thematiques_parlement.xlsx` : 10 thèmes × ~50 termes FR/EN/IT (pour la problématique « où l'émotionnalité monte »).
- **Tâche 1 — prédiction** : prédire **2 cibles** par discours : `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean` (régression). Format soumission = `y_test_zero.csv` (`id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`, 372 812 lignes). **Métrique : CCC de Lin** (concordance), un leaderboard par cible, 10 soumissions chacun, fin dim. 16h, split public/privé (confirmé mentors + HFactory).
- **Pas de y_train, confirmé par les mentors : tâche NON SUPERVISÉE.** Il faut approcher la cible à partir des features fournies ; le leaderboard est le seul retour sur la vérité.
- **Tâche 2 — innovation** : répondre à une question sociétale ; 5 pistes indicatives (pas besoin d'en déclarer une) : (1) où l'émotionnalité monte au-delà du thème, (2) comparer les parlements, (3) émotionnalité robuste et explicable, (4) émotion et théâtralité (interruptions, exclamations), (5) législatures et IA générative (détecter un discours IA). Dataset « Vox Populi » + 10 thèmes fournis.

## Règles qui changent la stratégie (Reglement art. 7, 7 bis, 7 ter)
- ❌ **Modèle pré-entraîné INTERDIT** (art. 7) → pas de BERT/CamemBERT/sentence-transformers, pas de vecteurs pré-entraînés téléchargés. Les GloVe déjà dans le dataset sont fournis par l'organisateur (OK). TF-IDF, n-grammes, modèles entraînés from scratch : OK.
- ❌ **AutoML interdit** (AutoGluon, H2O, auto-sklearn, FLAML, TPOT ; liste complétable au démarrage). Optuna sur LightGBM = a priori OK (pas listé) — à confirmer.
- IA générative et API : **uniquement versions gratuites**. Aucun service payant ni GPU perso. GPU = ceux de l'organisateur (HFactory). Scraping interdit.
- Données : pas de ré-identification, pas de croisement avec d'autres données personnelles, **ne pas attribuer nominativement des opinions/intentions à un député**, ne pas reconstituer le test depuis les sources publiques, ne pas conserver les données après le concours.
- Code : **Python uniquement (.py/.ipynb)**, publié sous licence open source (LGPL v3 conseillé) avec la mention d'en-tête de l'art. 10. Le volet données = au moins la moitié du travail.

## Livrables (4, tous obligatoires sinon exclusion)
1. **Code + prédictions** (leaderboard, **10 soumissions max** [À CONFIRMER]) ; exécutable en live (assessment 10 000 lignes).
2. **Dossier de démarche** (.pdf/.pptx/.docx) : approche, méthodologie, **limites (biais)**, organisation de l'équipe, valorisation. Slides : « paper 2 p. + white book 1 p. » [À CONFIRMER : 2+1 pages vs 4 pages].
3. **Maquette cliquable** (Figma, web app, **.html** ou page github.io) accessible jusqu'à la fin des délibérations.
4. **Vidéo 2 min 30 → 3 min** (min ET max), sans montage, orateurs visibles quand ils parlent, 1 support visuel possible.
Pitch live : 3 min, uniquement pour les 12 finalistes (sélection sur les livrables).

## Les 5 prix (règlement) + prix annoncés en slides
Excellence technique (meilleur score LB, connu dimanche 16h) · Démarche scientifique (justification, état de l'art, **limites et biais**) · Innovation (maquette la plus innovante et aboutie) · Meilleur pitch (projection marché/usage : citoyens, institutions, médias) · Coup de cœur du public. Les slides citent aussi un prix **International** (meilleures comparaisons entre parlements) et un lot Adopt AI (6 tickets + pitch Grand Palais 2 déc.). Une équipe ne gagne qu'un prix.

## Jury
3 profs Hi! PARIS, 1 membre par partenaire (TotalEnergies, Capgemini, L'Oréal, VINCI, Schneider), 1 membre Hi! PARIS, experts du thème (Yann Algan, HEC, parrain scientifique).

## Compute / contraintes
- HFactory (Data Factory) : hébergement des données + dépôt des prédictions ; GPU de l'organisateur seulement. Laptop perso CPU autorisé (pas de GPU perso).
- Volumétrie : 2 Go de CSV → lecture par colonnes/parquet, `clean_text` à part ; RAM à surveiller. Frugalité : features précalculées d'abord, texte ensuite.
- Pas de budget API : économiser les tokens.

## Équipe (6 personnes, constituée à la fin de la cérémonie)
| Prénom | Formation | Forces | Rôle |
|---|---|---|---|
| Moi | | ML, Claude Code | ML lead |
| | | | |
