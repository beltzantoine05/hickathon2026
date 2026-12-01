# Hi!ckathon 2026 — Team 54 (AI & Democracy)

**Website: https://beltzantoine05.github.io/hickathon2026/** (source in `docs/`: HTML, CSS, vanilla JS)

Sofian BOUTAYEB · Tsiory RAKOTOHARILALAO · Axelle BENFREDJ · Antoine BELTZ · Teodor André MISUN

Predicting the valence (CCC 0.64) and arousal (CCC 0.60) of parliamentary speeches without labels, and comparing
five parliaments. Assessment notebooks: `valence_pipeline.ipynb`, `arousal_pipeline.ipynb`. Comparative notebooks:
`03_comparing_parliaments.ipynb` to `06_plot_valence_arousal_romance_vs_anglosaxon.ipynb`. White paper:
`white_paper_parliamentary_rhetoric_en-v11.pdf`.

---

# Kit Hi!ckathon 2026 — Claude Code

Un agent principal, 9 sous-agents spécialisés, 9 commandes calées sur le déroulé du week-end, et un pipeline ML tabulaire testé (`hk/`) pour ne perdre aucune minute vendredi soir.

```
CLAUDE.md               règles de l'agent principal (chargé à chaque message : volontairement court)
BRIEF.md                règles et livrables (pré-rempli avec l'édition 2025, [À CONFIRMER] ce soir)
STATE.md                journal de bord tenu par l'agent
reference/              éditions précédentes + guide si les données sont des images (IMAGES.md)
hk/                     pipeline : profile, cv, tune, blend, submit, explain, fit-full, predict, assess,
                        image-profile, embed (images -> variables via un backbone pré-entraîné)
.claude/agents/         data-scout · ml-strategist · ml-engineer · validation-guardian · code-reviewer
                        business-strategist · report-writer · pitch-coach · judge
.claude/skills/         /kickoff /baseline /next /submit /checkpoint /business /report /pitch /final-check
.claude/settings.json   autorise sans confirmation les commandes du pipeline et les lectures courantes
claude-ai-project/      instructions pour les coéquipiers business qui utilisent claude.ai
```

## Avant ce soir (30 min)
1. Crée un repo privé, copie le kit dedans, `pip install -r requirements.txt`.
2. Test à blanc : mets un petit CSV dans `data/` (par exemple un dataset sklearn), adapte `hk/config.py`, puis `python -m hk.run profile`, `cv --model lgbm`, `status`. Ça prend 5 minutes et ça évite toute surprise d'installation.
3. Lance `claude` dans le repo, vérifie que `/kickoff` apparaît et que les agents sont listés.
4. Si tu utilises JetBrains, installe le plugin Claude Code pour voir les diffs dans l'IDE.
5. **Au cas où le sujet contiendrait des images**, installe aussi `requirements-images.txt` ce soir (torch est un gros téléchargement, ne le découvre pas sur le wifi de l'ENSTA), puis télécharge les poids une première fois pour les mettre en cache :
   `python -c "import timm; timm.create_model('convnext_tiny.fb_in1k', pretrained=True)"`

## Où tourne le code ?
L'an dernier, les données étaient sur HFactory (JupyterLab / VS Code avec CPU/GPU) et sur un Google Drive. Deux options, à décider à l'ouverture :
- **Laptop (recommandé pour l'agent)** : télécharge les données dans `data/`, Claude Code travaille en local. 1,7 M lignes × 250 colonnes tiennent en mémoire grâce à la réduction de types et au cache parquet.
- **HFactory pour les runs lourds** : pousse le repo, lance `python -m hk.run cv ...` depuis le terminal HFactory (surtout la nuit, puisque tu rentres chez toi), récupère `artifacts/` ensuite. Si le terminal HFactory a accès à internet, tu peux même y installer Claude Code.

## Le week-end
- Vendredi : `/kickoff` (colle le student guide et la description des données) → `/baseline` → entraînements de nuit.
- Samedi : boucle `/next` + `/submit` côté ML ; `/business` dès le matin pour que les autres membres avancent ; `/checkpoint` toutes les 3 h.
- Dimanche : `/report`, `/pitch`, vidéo tournée avant 13h, `/final-check` à 14h, dépôt avant 16h, puis code assessment.

## Tenir le budget de tokens
- Session principale en Sonnet (`/model sonnet`). Seuls `ml-strategist`, `business-strategist` et `judge` utilisent Opus, et on les appelle rarement.
- L'agent ne lit jamais les données brutes : tout passe par `profile`, `status` et des résumés de moins de 30 lignes.
- `/compact` à chaque changement de phase, `/clear` si tu changes complètement de sujet (après mise à jour de `STATE.md`, qui sert de mémoire).
- Les runs longs tournent en tâche de fond avec des logs, sans polling.

## Répartition conseillée pour 6 personnes
2 ML (toi + la personne la plus technique), 1 data-insights qui fait le pont avec le business, 1 business lead, 1 rédaction du rapport, 1 pitch et design. Les trois derniers utilisent le Projet claude.ai.

## À vérifier sur place
Quelle soumission compte (dernière, meilleure, choisie), split public/privé, format du CSV, langue du rapport et de la vidéo, crédits GPU, et si les règles 2025 (10 soumissions, 4 pages, assessment sur 10k lignes) sont reconduites.
