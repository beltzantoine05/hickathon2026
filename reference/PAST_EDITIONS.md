# Ce qui a marché aux éditions précédentes (résumé — idées seulement, ne jamais copier le code)

## #6 — 2025 · AI & Education · PISA
- Données : 2015/2018/2022 fusionnés, ~1,7 M élèves, 250+ variables (questionnaire nettoyé et groupé par thèmes) + scores par item et temps de réponse. X_train.csv ≈ 1,2 Go. Glossaire des variables fourni.
- Tâche : régression de MathScore (métrique RMSE). Tâche 2 : une problématique parmi 4 (motivation, continuité éducative, compétences numériques, santé mentale).
- Notre équipe (top 10 / 70) : autoencodeur débruitant (DAE) sur les variables socio-économiques + AutoGluon (stacking CatBoost / LightGBM / NN), imputation KNN, CV répétée. Puissant mais lourd : difficile à faire tourner en live et peu « frugal ».
- Équipe 46 (R² 0,75) : stacking XGBoost + RF + Ridge, Optuna. 7 transformateurs, dont : **suppression des colonnes liées aux maths (fuite de la cible)** sauf le temps total, transformation des temps (1/log t, NaN = section non faite), scores lecture/sciences absents → 0 (« domaine non testé »), suppression des colonnes > 30 % de NaN, encodage oui / non / non-réponse. Business : Motiva'Class, chaque fonctionnalité reliée à un insight validé statistiquement.
- Équipe 26 (RMSE 82,2 sur l'échelle brute) : CatBoost + GridSearch, sélection de features par corrélation, prototype Streamlit ; business santé mentale avec argument d'IA frugale.

## #5 — 2024 · AI & Sustainability · niveaux des nappes phréatiques
- Classification multiclasse sur un dataset construit à partir de sources publiques (piézométrie, météo, INSEE, prélèvements).
- 2e : surtout un **prétraitement très soigné** (colonnes inutiles, NaN catégorielles → modalité « na » au-delà d'un seuil), puis XGBoost profond (5k-15k arbres, profondeur 10-13) et **vote entre les 5 meilleurs CSV**.
- 3e : XGBoost + LightGBM + CatBoost réglés avec Optuna sur un sous-échantillon, puis **stacking Ridge**. Pas de feature engineering agressif.

## Leçons
1. Les GBDT bien réglés + un ensemble simple gagnent ; les gains viennent d'abord de la compréhension des données.
2. Le dataset contient presque toujours des **fuites** (variables dérivées de la cible) : les repérer tôt, les retirer, l'expliquer dans le rapport (point fort pour le prix Scientific approach).
3. La non-réponse est informative dans les questionnaires (indicateurs de NaN, nombre de NaN par ligne).
4. Gros volume → tuner sur sous-échantillon, entraîner le final sur tout.
5. Le code doit rester exécutable en live sur 10k lignes : pipeline léger côté inférence.
