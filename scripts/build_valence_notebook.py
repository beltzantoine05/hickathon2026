"""Generate notebooks/valence_pipeline.ipynb: the valence pipeline, one explained step per cell.

Run:  python scripts/build_valence_notebook.py
The notebook recomputes every step explicitly (frozen parameters shown) and checks at the end that the result is
identical to the official pipeline (`python -m hk.unsup predict --name s38_valence_short`).
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Hi!ckathon 2026 — **Valence** prediction pipeline

> *The present code is developed during a contest called "HI!CKATHON" organized at the request of HEC Paris and
> Institut Polytechnique de Paris, in the context of the Hi! PARIS Center.* — Licence: LGPL v3.
>
> Author of this pipeline: Antoine Beltz (team 54).

**Goal.** Predict, for each parliamentary speech, its valence `valence_chunks_weighted_mean` (between 0 and 1).
There are **no training labels**: the score is built from lexicons, rules and a calibration on the metric (Lin's CCC),
step by step. Leaderboard score: **0.64**.

**Recipe overview** (submission `s38_valence_short`):

| # | Step | Idea in one sentence |
|---|---|---|
| 1 | NRC lexicon + negation | mean valence of the words, flipped after "not / ne… pas" |
| 2 | Second French measure | the lexicon applied to the original French text, averaged with the organisers' measure (made on a translation) |
| 3 | English without courtesy | the measure recomputed ignoring "hon. Friend", "amendment"… |
| 4 | Shrinkage | a 3-word speech is unreliable: pull it towards the mean |
| 5 | Intensifiers | "very", "deeply" push the score further from neutral |
| 6 | VADER | a second English instrument (lexicon + rules) |
| 7 | GloVe distillation | a small auxiliary model keeps the part of the score explained by overall meaning |
| 8 | Text distillation | a second auxiliary model (TF-IDF + ridge) keeps the part explained by the words |
| 9 | Speech length | at equal meaning, short speeches are more positive (found with a leaderboard probe) |
| 10 | Per-parliament calibration | mean and standard deviation of each parliament matched to the target's |

**External resources**: **NRC VAD v2.1** lexicon and its French table (v1), **NLTK** (VADER, Snowball stemmer),
**scikit-learn / LightGBM**. No pre-trained model. The two models of steps 7 and 8 are trained from scratch on the
training speeches to reproduce **our own score** (no label exists in this task); auxiliary models of this kind were
confirmed as allowed by the organisers.

**Code transparency.** The notebook recomputes every step itself. The only functions imported from `hk/` (the same
code that produced the submissions) are listed below; their full source code is printed in **appendix A**, and
**appendix B** retrains both auxiliary models from the training data to check that they give the frozen models used
here.

| Imported function | File | Role |
|---|---|---|
| `nrc.lexicons`, `nrc.speech_scores` | `hk/nrc.py` | lexicon loading; NRC valence of a text (negation, French stems, courtesy filter) |
| `preprocess.prepare_frame`, `preprocess.add_own_nrc`, `data.reduce_memory` | `hk/preprocess.py`, `hk/data.py` | preprocessing: our NRC and VADER measures per speech |
| `valence_distil.fit` / `load` | `hk/valence_distil.py` | training / loading the GloVe model (step 7) |
| `valence_distil_text.fit` / `load` | `hk/valence_distil_text.py` | training / loading the text model (step 8) |
| `valence_length.fit` / `load` | `hk/valence_length.py` | frozen length statistics (step 9) |
| `unsup.predict_frame` | `hk/unsup.py` | official pipeline, used **only** for the final equality check |
""")

md("""
## 0. Parameters
The only setting to change: the file to predict (same format as `x_test_final.csv`, with the `clean_text` column).
""")
code("""
from pathlib import Path
import json, os, time
import numpy as np
import pandas as pd

INPUT_FILE = "data/x_test_final.csv"     # file to predict, same format as x_*_final.csv
N_ROWS = 10000                           # read only the first N rows (None = whole file)
DEMO_4_PARLIAMENTS = False               # True = demo: 2,500 speeches of each parliament (every step visible)
OUTPUT_FILE = "predictions_valence.csv"  # output file
SPEC_NAME = "s38_valence_short"          # frozen recipe and calibration of the final submission

ROOT = Path.cwd()
while not (ROOT / "hk").exists() and ROOT != ROOT.parent:   # the notebook may be started from a sub-folder
    ROOT = ROOT.parent
os.chdir(ROOT)
if DEMO_4_PARLIAMENTS:                   # mixed sample, so that every step (French and English) is visible
    INPUT_FILE = "artifacts/demo_mixed_10k.csv"
    x = pd.read_parquet("data/parquet/x_test_final.parquet")
    x = x.groupby("source", observed=True, group_keys=False).sample(2500, random_state=0)
    txt = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"]
    Path("artifacts").mkdir(exist_ok=True)
    x.assign(clean_text=txt.reindex(x["id"]).to_numpy()).to_csv(INPUT_FILE, index=False)
spec = json.loads((ROOT / "hk/assets/specs" / f"{SPEC_NAME}.json").read_text())["valence"]
t_start = time.time()
print("project:", ROOT.name, "| recipe:", spec["recipe"])
""")

md("""
## 1. Prerequisites
The lexicons are not in the repository (non-commercial licence): download them once with
`python -m hk.nrc download` (NRC) and `python -c "import nltk; nltk.download('vader_lexicon')"` (VADER).
This cell checks that they are there.
""")
code("""
from hk import nrc
uni, mwe, fr_uni = nrc.lexicons()          # clear error if the NRC lexicon is missing
from nltk.sentiment.vader import SentimentIntensityAnalyzer
SentimentIntensityAnalyzer()               # error if the VADER lexicon is missing
print(f"NRC: {len(uni):,} English words, {len(mwe):,} expressions, {len(fr_uni):,} French words | VADER: OK")
""")

md("""
## 2. Loading and preprocessing
`prepare_frame` reads the text of each speech and adds, without any learning:
- **dates**, procedural formulas, empty GloVe vectors flagged as missing;
- **`own_V_s` / `own_n_s`**: our NRC valence on the **original French text** (words matched by Snowball stem) and the number of recognised words;
- **`own_V_f` / `own_n_f`**: our NRC valence on English text, **without courtesy and procedure words**;
- **`vader_f`**: the VADER score of English speeches (courtesy words removed from its lexicon too).

The raw text (`clean_text`) is kept aside for step 8.
""")
code("""
from hk.preprocess import prepare_frame
from hk.data import reduce_memory
raw = pd.read_csv(INPUT_FILE, nrows=N_ROWS, low_memory=False)
assert {"id", "source", "clean_text"} <= set(raw.columns), "columns id / source / clean_text expected"
df = reduce_memory(prepare_frame(raw.copy()))
df = df.assign(clean_text=raw.set_index("id")["clean_text"].reindex(df["id"]).to_numpy())
src = df["source"].astype(str).to_numpy()
FR = np.isin(src, ["assemblee", "senat"]); EN = ~FR
print(f"{len(df):,} speeches | by parliament: {pd.Series(src).value_counts().to_dict()}")
df[["source", "nrc_V_mean", "nrc_hit_count_log", "own_V_s", "own_n_s", "own_V_f", "own_n_f", "vader_f"]].head()
""")

md("""
## 3. Step 1 — Lexicon measure, negation-corrected
The organisers provide `nrc_V_mean`, the mean NRC valence of the words (computed on an English translation). Words
following a negation ("**not** good") are counted the other way round: their valence `v` becomes `1 − v`.
`n` = number of words recognised by the lexicon.

*Measured gain: +0.04 (s04 → s05).*
""")
code("""
from hk import valence_nrc as V
st6 = json.loads(V.ASSET6.read_text())       # frozen recipe parameters (computed without any target)
share = df["ctx_negation_scope_hit_fraction"].to_numpy(float)
v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(float)
m = df["nrc_V_mean"].to_numpy(float) - 2 * share * (v_neg - 0.5)
n = np.expm1(df["nrc_hit_count_log"].to_numpy(float))
print(f"corrected measure: mean {m.mean():.3f} | {np.mean(share > 0):.0%} of speeches have a word in a negation scope")
""")

md("""
## 4. Step 2 — Second measure for French speeches
The organisers' measure goes through a noisy translation. We also measure valence **on the original French text** and
average both, weighted by their number of words: two measures with independent noise give a more precise estimate.

*Measured gain: +0.04 (s07 → s09).*
""")
code("""
vs, ns = df["own_V_s"].to_numpy(float), df["own_n_s"].to_numpy(float)
ok = FR & np.isfinite(vs) & (ns > 0)
m[ok] = (n[ok] * m[ok] + ns[ok] * vs[ok]) / (n[ok] + ns[ok])
n[ok] = n[ok] + ns[ok]
print(f"{ok.sum():,} French speeches pooled | recognised words (median): {np.median(n[FR]) if FR.any() else 0:.0f}")
""")

md("""
## 5. Step 3 — English speeches: measure without courtesy or procedure words
"I thank the **hon. Friend**", "the **amendment**"… are scored positive by the lexicon although the statement is
neutral. For English speeches we use our own NRC computation, which ignores these words.

*Measured gain: part of s10 (+0.04).*
""")
code("""
vf, nf = df["own_V_f"].to_numpy(float), df["own_n_f"].to_numpy(float)
ok = EN & np.isfinite(vf) & (nf > 0)
m[ok], n[ok] = vf[ok], nf[ok]
print(f"{EN.sum():,} English speeches in the file, {ok.sum():,} replaced by the courtesy-free measure"
      + ("" if EN.any() else " (no English speech in this file: step without effect)"))
""")

md("""
## 6. Step 4 — Shrinkage towards the mean
With few recognised words the mean is very noisy (one word changes everything). Formula:
`s = (n·m + k·μ) / (n + k)` with **k = 5**: a 5-word speech weighs as much as the overall mean μ, a 100-word speech
keeps almost its own measure.

*Measured gain: +0.13 with the right calibration (s01 → s04).*
""")
code("""
K, mu = V.K6, st6["mu"]
s = (n * m + K * mu) / (n + K)
print(f"k = {K}, mu = {mu:.4f} | std before {np.nanstd(m):.4f} -> after {np.nanstd(s):.4f}")
""")

md("""
## 7. Step 5 — Intensifiers
After "very", "deeply", "très"… the distance to neutral is amplified: `s ← s + 0.5 · intensified_share · (s − μ)`.
""")
code("""
inten = np.nan_to_num(df["ctx_intensifier_scope_hit_fraction"].to_numpy(float))
s = s + 0.5 * inten * (s - mu)
print(f"{np.mean(inten > 0):.0%} of speeches contain an intensifier")
""")

md("""
## 8. Step 6 — VADER, a second instrument for English
VADER (NLTK) is another human-rated lexicon, with rules (negation, "but", capitals, "!"). It measures something
different from NRC (correlation ≈ 0.3): it is added with weight **1.0** to English speeches, keeping the mean and
standard deviation of the English block.

*Measured gain: part of s10; removing it costs 0.02 (s11).*
""")
code("""
v = df["vader_f"].to_numpy(float)
en = EN & np.isfinite(v)
new = (s[en] - st6["en"][0]) / st6["en"][1] + V.VADER6 * (v[en] - st6["vader"][0]) / st6["vader"][1]
s[en] = (new - st6["new"][0]) / st6["new"][1] * st6["en"][1] + st6["en"][0]
s = np.where(np.isfinite(s), s, st6["s"][0])
z_base = (s - st6["s"][0]) / st6["s"][1]            # standardised base score (= submission s13, 0.56)
print(f"standardised base score: mean {z_base.mean():+.3f}, std {z_base.std():.3f}")
# z_base uses a mean and std FROZEN on the whole test set (4 parliaments), so the transformation is the same for any
# file. On a given file the mean is therefore not exactly 0 (negative if the file mostly contains parliaments slightly
# less positive than average). It is not a negative valence: the final [0, 1] scale is set in step 10.
print("by parliament:", {p: round(float(z_base[src == p].mean()), 3) for p in np.unique(src)})
""")

md("""
## 9. Step 7 — GloVe distillation (auxiliary model)
A LightGBM was trained **once**, on 300,000 **training** speeches, to reproduce **our base score** from the 50 GloVe
coordinates alone (the overall meaning of the speech). Its prediction keeps the part of the score explained by meaning
and smooths the noise of isolated words. It weighs **35%** of the final score (step 8).

*Measured gain: +0.02 (s21b → s24). Model frozen in `hk/assets/valence_distil.joblib`.*
""")
code("""
from hk import valence_distil as D
from hk.preprocess import GLOVE
dst = D.load()
zb = (V.score6(df) - dst["z_base"][0]) / dst["z_base"][1]          # same base score, standardised as in training
assert np.allclose(V.score6(df), z_base)                           # check: our step-by-step computation = the recipe
zd = (dst["model"].predict(df[GLOVE].to_numpy(float)) - dst["z_distil"][0]) / dst["z_distil"][1]
print(f"correlation base score / distilled view: {np.corrcoef(zb, zd)[0, 1]:.2f}")
""")

md("""
## 10. Step 8 — Text distillation (second auxiliary model)
Same idea as step 7, with another view of the speech: the **words of the original text**.

**TF-IDF** (*term frequency – inverse document frequency*) turns each speech into a vector of numbers: one entry per
word or word pair of the vocabulary (100,000 terms, those present in at least 5 speeches). An entry is large when the
term is **frequent in this speech** (TF, here in log) but **rare across speeches** (IDF): "the" or "de" weigh almost
nothing, "scandal" or "thank" weigh a lot. Each vector is then normalised, so that speech length does not matter.

**Ridge regression**: a linear regression, `score ≈ Σ term_weight × TF-IDF_term`, whose weights are **penalised**
(penalty α = 3 on the sum of squared weights). With 100,000 terms, many of them rare, an ordinary regression would
memorise; the penalty keeps weights small and stable. The model is linear, hence readable: each term has a weight,
positive or negative (printed below).

**What it learns.** There is no label in this task: the model was trained **once**, on 300,000 **training**
speeches, to reproduce **our base score** (steps 1 to 6) from the words alone. It keeps what, in the words,
consistently explains our score over hundreds of thousands of speeches (out-of-sample R² 0.77), and leaves aside the
noise specific to each speech (a badly matched word, an isolated formula). The two distillations smooth different
noises; score = **30%** base + **35%** GloVe + **35%** text.

*Measured gain: +0.01 (s24 → s26b), whereas s25 (more GloVe alone) gained nothing. Model frozen in
`hk/assets/valence_distil_text.joblib`.*
""")
code("""
from hk import valence_distil_text as T
stT = T.load()                                             # frozen TF-IDF vectoriser + ridge (learned on train)
X = stT["vectorizer"].transform(df["clean_text"].fillna("").astype(str))   # speech -> TF-IDF vector
zt = (stT["model"].predict(X) - stT["z_text"][0]) / stT["z_text"][1]       # ridge -> distilled score, standardised
assert np.allclose(zt, T.text_distil(df))
terms, w = stT["vectorizer"].get_feature_names_out(), stT["model"].coef_
print(f"{X.shape[1]:,} terms; most positive weights:", ", ".join(terms[np.argsort(w)[-12:][::-1]]))
print("most negative weights:", ", ".join(terms[np.argsort(w)[:12]]))
score = 0.3 * zb + 0.35 * zd + 0.35 * zt
assert np.allclose(score, T.score(df, (0.3, 0.35, 0.35)))  # check: equals the official recipe
print(f"correlations with the base score: GloVe {np.corrcoef(zb, zd)[0, 1]:.2f}, text {np.corrcoef(zb, zt)[0, 1]:.2f}, "
      f"GloVe/text {np.corrcoef(zd, zt)[0, 1]:.2f}")
""")

md("""
## 11. Step 9 — Speech length
Our score was almost independent of speech length within each parliament. A leaderboard **probe** (s37: add length
with a weight of +1) dropped the score from 0.61 to 0.31: the target is therefore **higher for short speeches** (same
finding as for arousal). The two scores give the optimal weight (−0.36 to −0.40); we keep **−0.35**. Both terms are
standardised **within each parliament** with frozen statistics (`hk/assets/valence_length.json`). Plausible
explanation: the target is a mean over text chunks; a short intervention ("Très bien !", "Bravo") fits in a single,
often strongly marked chunk, while a long speech averages many neutral passages.

*Measured gain: +0.03 (s26b → s38), predicted 0.64–0.66.*
""")
code("""
from hk import valence_length as L
stL = L.load()                                             # frozen mean / std per parliament
def z_parl(x, stats):                                      # standardisation within each parliament
    mu = np.array([stats.get(p, stats["_all"])[0] for p in src]); sd = np.array([stats.get(p, stats["_all"])[1] for p in src])
    return (x - mu) / sd
t = pd.DataFrame({"r": score, "L": df["log_n_words"].to_numpy(float), "source": src})
score = z_parl(t.r.to_numpy(), stL["r"]) + L.LAM_FINAL * z_parl(t.L.to_numpy(), stL["L"])
assert np.allclose(score, L.score(df, L.LAM_FINAL))       # check: equals the official recipe
print(f"length weight: {L.LAM_FINAL} | correlation score / length by parliament:",
      {p: round(float(np.corrcoef(score[src == p], t.L[src == p])[0, 1]), 2) for p in np.unique(src)})
""")

md("""
## 12. Step 10 — Per-parliament calibration
CCC penalises a wrong mean or standard deviation even when the ranking is right. Each parliament gets a **fixed affine
map**: `prediction = target_mean + target_sd × (score − score_mean) / score_sd`, clipped to [0, 1]. The target values
come from leaderboard probes (allowed by the organisers); the transformation is the same whatever the predicted file.

*Measured gain: +0.02 (s13 → s21b).*
""")
code("""
def affine(x, g):
    x = np.where(np.isfinite(x), x, g["src_mean"])
    return np.clip((x - g["src_mean"]) / g["src_std"] * g["std"] + g["mean"], 0, 1)

pred = affine(score, spec)                                  # global scale
for parl, g in spec["group"].items():
    sel = src == parl
    pred[sel] = affine(score[sel], g)
pd.DataFrame({parl: {"target mean": g["mean"], "target std": g["std"]} for parl, g in spec["group"].items()}).T
""")

md("""
## 13. Checks and output file
- no missing value, values in [0, 1], one id per row;
- **equality with the official pipeline** (`hk.unsup.predict_frame`, which produced the submission);
- total run time.
""")
code("""
out = pd.DataFrame({"id": df["id"].to_numpy(), "valence_chunks_weighted_mean": pred})
assert out["valence_chunks_weighted_mean"].notna().all() and out["valence_chunks_weighted_mean"].between(0, 1).all()
assert out["id"].is_unique

from hk.unsup import predict_frame
official = predict_frame(df, {"valence": spec})["valence_chunks_weighted_mean"].to_numpy()
assert np.allclose(pred, official), "mismatch with the official pipeline"

out.to_csv(OUTPUT_FILE, index=False, float_format="%.4f")
print(f"OK: {len(out):,} predictions written to {OUTPUT_FILE} in {time.time() - t_start:.1f} s "
      f"(identical to the official pipeline)")
out.describe().loc[["mean", "std", "min", "max"]]
""")

md("""
## Appendix A — Source code of the imported functions
Everything is in the repository; this cell prints the code of the functions used above (NRC measures,
preprocessing, training of the two auxiliary models, length statistics).
""")
code("""
import inspect
from hk import nrc, preprocess, valence_distil, valence_distil_text, valence_length
for f in (nrc.speech_scores, preprocess.add_own_nrc, valence_distil._train_frame, valence_distil.fit,
          valence_distil_text.fit, valence_length.fit):
    print(f"# ===== {f.__module__}.{f.__name__}  ({Path(inspect.getsourcefile(f)).relative_to(ROOT)}) =====")
    print(inspect.getsource(f))
""")

md("""
## Appendix B — Retrain the auxiliary models (check)
The models of steps 7 and 8 are frozen in `hk/assets/`. Setting `RETRAIN = True` retrains them **from scratch** on the
training data (≈ 5 to 10 min, files `data/parquet/x_train_final*.parquet`), with the same seed, in a temporary folder,
then compares their predictions with those of the frozen models: this checks that they were produced by the code of
appendix A, from the training data and our score, and nothing else.
""")
code("""
RETRAIN = False
if RETRAIN:
    import tempfile, shutil
    from hk import valence_distil as D, valence_distil_text as T
    tmp = Path(tempfile.mkdtemp())
    frozen = {"glove": D.load()["model"].predict(df[GLOVE].to_numpy(float)), "text": T.text_distil(df)}
    old = D.ASSET, T.ASSET
    D.ASSET, T.ASSET = tmp / "g.joblib", tmp / "t.joblib"
    try:
        D.fit(); T.fit()
        D.load.cache_clear(); T.load.cache_clear()
        new = {"glove": D.load()["model"].predict(df[GLOVE].to_numpy(float)), "text": T.text_distil(df)}
        for k in frozen:
            print(f"{k} model: correlation retrained / frozen = {np.corrcoef(frozen[k], new[k])[0, 1]:.4f}")
    finally:
        D.ASSET, T.ASSET = old; D.load.cache_clear(); T.load.cache_clear(); shutil.rmtree(tmp)
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "hickathon", "display_name": "Hickathon (.venv)", "language": "python"}
path = ROOT / "notebooks" / "valence_pipeline.ipynb"
nbf.write(nb, path)
print(f"==> {path.relative_to(ROOT)}")
