---
name: report
description: Rédige ou met à jour le rapport PDF de 4 pages maximum avec les sections imposées, à partir des expériences, des figures et du volet business.
disable-model-invocation: true
---

Rapport.

1. Prépare le matériel : `python -m hk.run status --top 15` (tableau d'ablation), `python -m hk.run explain` si `shap_top.png` est absent ou obsolète, temps de calcul cumulés de `artifacts/experiments.csv` (frugalité), `business/brief.md`.
2. Délègue la rédaction au `report-writer`.
3. Délègue la relecture au `judge` (angle Scientific approach + Interdisciplinarity), puis intègre les corrections prioritaires.
4. Vérifie : 4 pages maximum, sections obligatoires toutes présentes, chaque chiffre traçable, figures lisibles.
