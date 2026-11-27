# Si les données contiennent des images

## 1. Comprendre (30 min max)
- Configure `IMAGE_DIR` et `IMAGE_COL` dans `hk/config.py` (sans `IMAGE_COL`, les fichiers doivent s'appeler `<id>.<ext>`).
- `python -m hk.run image-profile` : nombre d'images, images manquantes, tailles, formats, et une planche de 16 miniatures avec leur label (`artifacts/reports/images_sample.png`). Regarde cette planche, pas les images une à une.
- Questions à trancher : que représente la cible (classe, valeur, présence d'un objet) ? Les images sont-elles homogènes (même cadrage, même source) ? Doublons ou quasi-doublons entre train et test (fuite possible) ? Plusieurs images par entité (patient, site, produit) → GroupKFold sur l'entité.

## 2. Baseline frugale (vendredi soir)
1. `pip install -r requirements-images.txt` (fait à l'avance si possible).
2. `python -m hk.run embed` : un backbone pré-entraîné **gelé** transforme chaque image en vecteur, réduit par ACP (`IMAGE_PCA`), sauvegardé dans `artifacts/features/`. Tourne en tâche de fond, sur GPU si disponible.
3. Ajoute le nom affiché dans `IMAGE_FEATURES`, puis `cv --model lgbm` et `cv --model linear` comme d'habitude. Les variables d'image se combinent automatiquement avec les colonnes tabulaires.
Pourquoi d'abord ça : quelques minutes de calcul, aucun entraînement de réseau, inférence légère pour l'assessment live, et un argument de frugalité tout trouvé pour le rapport.

## 3. Améliorations, par ordre de rentabilité
- **Meilleur backbone gelé** : `--backbone vit_small_patch14_dinov2.lvd142m` (DINOv2, excellentes représentations génériques, à privilégier sur GPU) ; comparer 2-3 backbones et les blender (diversité).
- **Moins d'ACP ou pas d'ACP** (`IMAGE_PCA = None`) si le modèle linéaire en profite.
- **Fine-tuning** (GPU obligatoire, à timeboxer) : backbone timm, quelques époques, learning rate bas (1e-4 à 3e-5), augmentations légères (flip, crop, color jitter adaptés au domaine), early stopping sur la même CV. Sauver les prédictions OOF/test au format `artifacts/preds/<exp_id>_oof.npy` / `_test.npy` et logguer dans `experiments.csv` pour qu'elles entrent dans le blend.
- **TTA** (test-time augmentation, par ex. flip horizontal) : gain souvent gratuit à l'inférence.
- **Fusion** image + tableau : déjà native via les embeddings ; un réseau multimodal dédié est rarement rentable en 44 h.

## 4. Pièges
- Le code assessment recalcule les embeddings depuis les images brutes (`assess` le fait automatiquement quand `IMAGE_FEATURES` est rempli) : mesure le temps sur 10 000 images **sur CPU**, en supposant qu'aucun GPU ne sera disponible pendant l'assessment. Si c'est trop lent, préfère un backbone plus petit.
- Les poids pré-entraînés se téléchargent au premier usage : fais-le en amont et vérifie qu'ils sont en cache (`~/.cache/huggingface`) sur la machine de l'assessment.
- Frugalité : note les temps d'embedding et de fine-tuning, et l'énergie si possible, pour la section du rapport.
- Explicabilité : SHAP sur des composantes ACP est peu parlant ; pour le rapport, préfère des exemples d'images bien ou mal prédites (planche de miniatures) et, si fine-tuning, des cartes de saillance (Grad-CAM).
