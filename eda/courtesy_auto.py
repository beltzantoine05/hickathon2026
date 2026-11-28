"""Find lexicon words whose valence is out of sync with the speeches they appear in (formulas, not emotion).

b_w = v_w - mean over speeches containing w of the speech valence computed WITHOUT w.  Frequent words with a
large positive (or negative) b_w are register words (courtesy, procedure) rather than emotional content.
Output: the words only (no lexicon values are stored, NRC licence).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from collections import defaultdict
from hk.nrc import lexicons, TOKEN, COURTESY, PROCEDURE
uni, mwe, fr_uni = lexicons()
X = pd.read_parquet("data/parquet/x_test_final.parquet", columns=["id", "source"])
T = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"]
en_ids = X.loc[~X.source.isin(["assemblee", "senat"]), "id"]
tot, cnt = defaultdict(float), defaultdict(int)
for t in T.reindex(en_ids).fillna(""):
    toks = [w for w in TOKEN.findall(t.lower()) if w in uni]
    if len(toks) < 3: continue
    vals = np.array([uni[w] for w in toks]); S, N = vals.sum(), len(vals)
    for w in set(toks):
        k = toks.count(w); ctx = (S - k * uni[w]) / (N - k) if N > k else np.nan
        if np.isfinite(ctx): tot[w] += ctx; cnt[w] += 1
rows = [(w, uni[w], tot[w] / cnt[w], cnt[w]) for w in cnt]
d = pd.DataFrame(rows, columns=["word", "v", "ctx", "f"]); d["b"] = d.v - d.ctx
d["impact"] = d.b * d.f / (d.f + 1000)
d["already"] = d.word.isin(COURTESY | PROCEDURE)
top = d[d.f >= 1000].reindex(d[d.f >= 1000].impact.abs().sort_values(ascending=False).index)
print("Mots les plus « hors contexte » (fréquence ≥ 1000), déjà dans la liste C marqués * :")
print(", ".join(f"{w}{'*' if a else ''}({b:+.2f})" for w, b, a in zip(top.word.head(60), top.b.head(60), top.already.head(60))))
top.to_csv("artifacts/reports/courtesy_auto_candidates.csv", columns=["word", "f", "already"], index=False)

# context pull ratio: how much a word drags its speeches' valence in its own direction (emotion: high; formula: ~0)
mu = d.ctx.mean()
d["pull"] = (d.ctx - mu) / (d.v - mu)
cand = d[(d.f >= 1000) & ((d.v - mu).abs() > 0.15)].sort_values("pull")
print(f"\nentraînement moyen des mots polarisés fréquents : {cand.pull.median():.3f}")
print("Mots qui n'entraînent PAS leur contexte (formules probables), * = déjà dans C :")
print(", ".join(f"{w}{'*' if a else ''}({p:+.3f})" for w, p, a in zip(cand.word.head(45), cand.pull.head(45), cand.already.head(45))))
print("\nMots qui l'entraînent le plus (émotion réelle) :", ", ".join(cand.word.tail(15)))
cand.to_csv("artifacts/reports/courtesy_auto_candidates.csv", columns=["word", "f", "pull", "already"], index=False)
