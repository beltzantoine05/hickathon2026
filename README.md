# Predicting the emotion of parliamentary debates without labels

**Hi!ckathon 2026 (Hi! PARIS, HEC Paris × Institut Polytechnique de Paris) — theme *AI & Democracy* — team 54**

Predict the **valence** (negative → positive) and **arousal** (calm → agitated) of 372,812 speeches from the French
National Assembly and Senate, the UK House of Commons and the US Congress — with **no training labels**, 24 leaderboard
submissions per target and scores rounded to 0.01. Then compare five parliaments (Italy added) and write a white paper
on emotional rhetoric and democracy.

| | Leaderboard (Lin's CCC) | from |
|---|---|---|
| **Valence** | **0.64** | 0.27 (raw lexicon) |
| **Arousal** | **0.60** | 0.13 (raw lexicon) |

No pre-trained model, no AutoML, CPU only: 10,000 speeches are scored in about 15 seconds.

**Website:** https://beltzantoine05.github.io/hickathon2026/ · **Scientific article:** [`report/article.tex`](report/article.tex) ·
**White paper:** [`report/white_paper_parliamentary_rhetoric.pdf`](report/white_paper_parliamentary_rhetoric.pdf)

---

## The problem

The target is the mean emotion of the text chunks of a speech, on [0, 1]. The organisers provide 214 precomputed
features (NRC VAD lexicon scores computed on an English machine translation, GloVe means, punctuation, negation…) and
the original text — but **no `y_train`**. The metric is Lin's concordance correlation coefficient:

```
CCC = 2ρσₚσᵧ / (σₚ² + σᵧ² + (μₚ − μᵧ)²) = ρ × scale factor
```

So we tuned the **ranking** (ρ) and the **scale** (mean, spread) separately, and, without cross-validation, made every
submission an experiment whose expected result was written down *before* submitting.

## Method: one score, then three layers

1. **A base score built without learning** (`hk/valence_nrc.py`, `hk/arousal_composite.py`)
   - NRC VAD v2.1 lexicon with negation (after "not / ne… pas", a word's valence v becomes 1 − v). **+0.04**
   - A second measure on the **original French text** (translated lexicon, Snowball stems), averaged with the
     organisers' measure made on a translation: two independent noises partly cancel out. **+0.04**
   - A courtesy / procedure filter ("hon. Friend", "amendment") and VADER as a second English instrument. **+0.04**
   - Empirical-Bayes shrinkage `s = (n·m + k·μ)/(n + k)`: a 3-word speech is mostly noise.
   - Arousal: the lexicon correlates only ≈ 0.2 with the target, so the base score is an equal-weight composite
     (lexicon, punctuation, "heat", procedural formulas).
2. **Distillation: denoising our own score** (`hk/valence_distil*.py`, `hk/arousal_distil*.py`, `hk/arousal_text.py`).
   Auxiliary models trained once on 300,000 *training* speeches learn to reproduce **our score** (there is no label to
   learn) from another view of the speech — LightGBM on GloVe ("meaning"), TF-IDF + ridge on the words. They keep what
   consistently explains the score and drop speech-specific noise. **+0.03** valence, **+0.05** arousal.
3. **Calibration by probes.** A *probe* is a submission changed along a single axis, read with a grid fixed in
   advance. Shifting one parliament by +0.10 and solving the CCC equations gave the target mean per parliament; each
   parliament gets a frozen affine map. **+0.02** (predicted 0.584, obtained 0.58).
4. **Speech length: a probe that discovers a variable** (`hk/valence_length.py`, `hk/arousal_length.py`). Adding
   +1 × length dropped arousal from 0.53 to 0.20: **short speeches score higher**. At identical calibration, the ratio
   of the two scores gives the variable's correlation with the target — and its optimal weight — without knowing the
   target's scale. Arousal: predicted 0.585, obtained **0.58**. Valence: predicted 0.64–0.66, obtained **0.64**.

## Deciding without labels: the comparator

<img src="report/comparator.png" width="620" alt="Score change versus change size for pairs of submissions">

Our first rule ("Spearman > 0.98 with the best submission = invisible change") was wrong: five of the six pairs
concerned moved the score. The retained comparator multiplies the **change size** `d = √(2(1 − r))` between two
submissions by an **efficiency** measured on 13 pairs of our own submissions (−0.13 to +0.19). Below d = 0.07 a change
is under the leaderboard rounding and is not worth a submission. *The comparator gives the size, the probe gives the
direction.* Details: [`experiments/`](experiments/).

## What did not work, and why

| Idea | ΔLB | Hypothesis |
|---|---|---|
| Assumed target scale σ = 0.02 | −0.10 | the target is 4× more dispersed: the scale factor collapses |
| NRC dominance (arousal) | −0.05 | implied correlation ≈ 0: another emotional axis |
| Signed negativity (arousal) | −0.03 | a negative speech is not judged more aroused |
| Extended courtesy list, no VADER | −0.02 | removes meaningful words; VADER was the engine |
| French VADER | −0.02 | English rules poorly transposed |
| Distillations only, base removed (valence) | −0.02 | the base score carries its own information |
| Denoiser trained on the test set | — | r = 0.999: it copies its input (dropped before submitting) |

## Comparing parliaments

<img src="docs/assets/img/nb06_circumplex.png" width="760" alt="Valence and arousal centroids by parliament">

- The organisers scored French and Italian speeches on an **English translation**. Rescored on the native text,
  Romance chambers are **calmer and more positive** (arousal −0.026 to −0.034, valence +0.017 to +0.051), while the
  UK and US barely move — a translation artefact.
- Differences **inside** a parliament dwarf differences **between** parliaments; English-speaking chambers speak longer
  (median 69 and 37 words vs 12–17), and about 1 French speech in 4 contains a "!" (a transcription habit as much as heat).

## Repository

```
hk/                  the pipeline: preprocessing, lexicon scores, distillation models, recipes, calibration, CLI
  assets/            frozen target-free statistics and models (+ specs/ of the final submissions)
notebooks/
  valence_pipeline.ipynb        final valence pipeline, one explained step per cell (Antoine)
  arousal_pipeline.ipynb        final arousal pipeline, one explained step per cell (Axelle)
  01_exploration, 02_…          exploratory data analysis
  03_comparing_parliaments      coverage, length, tone, time, exclamation marks
  04_native_nrc_rescoring       NRC VAD rebuilt for French / Italian, translation bias
  05_emotion_vs_length          emotional intensity vs speech length, Romance vs Anglo-Saxon
  06_valence_arousal_circumplex valence × arousal circumplex
experiments/         comparator, probe solvers and other analyses behind the final recipes
report/              scientific article (LaTeX), comparator figure, white paper (PDF)
docs/                project website (HTML, CSS, vanilla JS), served by GitHub Pages
scripts/             data conversion to parquet, generator of the valence notebook
```

## Reproduce

The competition data is not distributed (see [`data/README.md`](data/README.md)).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m hk.nrc download                                   # NRC VAD lexicons (non-commercial licence)
python -c "import nltk; nltk.download('vader_lexicon')"
python scripts/to_parquet.py                                # once, after placing the data in data/

# final predictions for any file in the competition format (first 10,000 rows here)
python -m hk.unsup predict --name s38_valence_short       --file data/x_test_final.csv --nrows 10000 --out valence.csv
python -m hk.unsup predict --name s38_arousal_gamble_live --file data/x_test_final.csv --nrows 10000 --out arousal.csv
```

The two pipeline notebooks recompute every step and assert equality with these commands; the valence notebook can
also retrain both auxiliary models from scratch and check that they match the frozen ones.

## Team 54 and contributions

| Member | Contributions |
|---|---|
| Antoine **BELTZ** | valence pipeline, probe calibration, comparator, scientific article, website |
| Axelle **BENFREDJ** | arousal pipeline, exploratory analysis (notebooks 01–03) |
| Tsiory **RAKOTOHARILALAO** | native-language NRC rescoring, emotion vs length, circumplex (notebooks 04–06) |
| Sofian **BOUTAYEB** | white paper, emotion vs length (notebook 05), custom-lexicon experiments |
| Teodor André **MISUN** | supervised-ensemble experiments |

External resources: NRC VAD lexicon v2.1 and its French / Italian tables (S. Mohammad, non-commercial licence, not
redistributed), NLTK (VADER, Snowball), scikit-learn, LightGBM.

## Licence

LGPL v3 (see [`LICENSE`](LICENSE)), as required by the contest rules:

> *The present code is developed during a contest called "HI!CKATHON" organized at the request of HEC Paris and
> Institut Polytechnique de Paris, in the context of the Hi! PARIS Center.*
