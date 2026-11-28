"""Prototype label-free arousal signals: NRC EmoLex 'hot' emotions (native FR/EN text), VADER intensity (EN),
per-sentence max hot share. Run from repo root: .venv/bin/python eda/arousal_hot_emotions.py
NRC EmoLex: non-commercial research, NO redistribution (README sec. 5) -> downloaded to data/external (git-ignored)."""
import io, re, sys, time, zipfile, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, ".")
EXT = Path("data/external/NRC-Emotion-Lexicon")
URL = "http://saifmohammad.com/WebDocs/Lexicons/NRC-Emotion-Lexicon.zip"
HOT, COOL = ["anger", "fear", "surprise"], ["trust", "sadness"]
TOK = re.compile(r"[a-zà-ÿœæ']+")

def load_lex():
    f = EXT / "OneFilePerLanguage"
    if not (f / "French-NRC-EmoLex.txt").exists():
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "curl/8"}), timeout=120).read()))
        EXT.parent.mkdir(parents=True, exist_ok=True); z.extractall(EXT.parent)
    out = {}
    for lang, col, fn in [("en", "English Word", "French-NRC-EmoLex.txt"), ("fr", "French Word", "French-NRC-EmoLex.txt"),
                          ("it", "Italian Word", "Italian-NRC-EmoLex.txt")]:
        d = pd.read_csv(f / fn, sep="\t", keep_default_na=False)
        d[col] = d[col].str.lower().str.strip()
        d = d[~d[col].str.contains(" ") & (d[col] != "") & (d[col] != "no translation")]
        e = d.groupby(col)[HOT + COOL].max()
        out[lang] = {w: (r[:3].sum(), r[3:].sum()) for w, r in zip(e.index, e.values)}  # (hot_count, cool_count)
    return out

def hot_scores(text, lex, nltk_sent=None):
    toks = TOK.findall(text.lower()); n = max(len(toks), 1); h = c = hits = 0
    for t in toks:
        v = lex.get(t)
        if v: h += v[0]; c += v[1]; hits += 1
    r = dict(hot_share=h / n, cool_share=c / n, hot_minus_cool=(h - c) / n, hot_ratio=(h + .5) / (h + c + 1.0))
    if nltk_sent is not None:
        sh = [sum((lex.get(t, (0, 0))[0]) for t in TOK.findall(s.lower())) / max(len(TOK.findall(s.lower())), 1)
              for s in nltk_sent(text)] or [0]
        r["sent_max_hot"] = max(sh)
    return r

def run(df, lex, sia, sent_tok):
    rows = []
    for t, s in zip(df.clean_text.fillna(""), df.source):
        lx = lex["en"] if s in ("uk_commons", "us_congress") else lex["fr"]
        lang = "english" if lx is lex["en"] else "french"
        r = hot_scores(t, lx, lambda x: sent_tok(x, language=lang))
        if lang == "english":
            sc = [abs(sia.polarity_scores(x)["compound"]) for x in sent_tok(t, language="english")] or [0]
            r.update(vader_abs=abs(sia.polarity_scores(t)["compound"]), vader_strong=np.mean([a > .5 for a in sc]))
        rows.append(r)
    return pd.DataFrame(rows, index=df.index)

if __name__ == "__main__":
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    from nltk.tokenize import sent_tokenize
    from hk import arousal_composite as AC, data as D
    lex = load_lex(); sia = SentimentIntensityAnalyzer()
    P = D._load("parquet/x_test_final.parquet", None)
    P = P.sample(50000, random_state=0)
    P["comp"] = AC.score(P)
    ids = P.id if "id" in P else P.index
    T = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"]
    P["clean_text"] = T.reindex(ids.values).values if "clean_text" not in P else P["clean_text"]
    S = run(P, lex, sia, sent_tok=sent_tokenize)
    A = pd.concat([P[["source", "comp", "nrc_A_mean"]], S], axis=1)
    en = A.source.isin(["uk_commons", "us_congress"])
    print("coverage (share texts with >0 hot or cool hit):")
    A["any"] = (A.hot_share + A.cool_share) > 0
    print(A.groupby("source")["any"].mean().round(3).to_dict())
    print("Spearman vs composite / nrc_A_mean (within-source z):")
    sig = [c for c in S.columns]
    Z = A.copy()
    for c in sig + ["comp", "nrc_A_mean"]:
        Z[c] = Z.groupby("source")[c].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    for c in sig:
        m = Z[c].notna() if c.startswith("vader") is False else en
        z = Z[m]
        print(f"{c:15s} comp {z[c].corr(z.comp, method='spearman'):+.2f}  nrcA {z[c].corr(z.nrc_A_mean, method='spearman'):+.2f}  "
              f"srcmean(raw) " + " ".join(f"{k[:3]}={v:.3f}" for k, v in A.groupby('source')[c].mean().dropna().items()))
    for c in ["hot_share", "hot_minus_cool"]:
        print(c, "within-source-z mean by source:", Z.groupby("source")[c].mean().round(2).to_dict())
    d10 = pd.read_csv("data/sample_x_test.csv").head(10000)
    t0 = time.time(); run(d10, lex, sia, sent_tokenize); print(f"runtime 10k rows: {time.time()-t0:.1f}s")
