import re, numpy as np, pandas as pd
EXT = "data/external"
v2 = pd.read_csv(f"{EXT}/v2/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt", sep="\t", keep_default_na=False)
v2["term"] = v2.term.str.lower()
uni = {w: (v + 1) / 2 for w, v in zip(v2.term, v2.valence) if " " not in w}
mwe = {w: (v + 1) / 2 for w, v in zip(v2.term, v2.valence) if " " in w}
fr = pd.read_csv(f"{EXT}/v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt", sep="\t", keep_default_na=False)
fr["ew"], fr["fw"] = fr["English Word"].str.lower(), fr["French Word"].str.lower().str.strip()
fr2 = fr[fr.ew.isin(uni) & ~fr.fw.str.contains(" ")].assign(v=lambda d: d.ew.map(uni)).groupby("fw").v.mean().to_dict()
X = pd.read_parquet("data/parquet/x_test_final.parquet", columns=["id", "source", "nrc_V_mean", "nrc_hit_count_log"])
T = pd.read_parquet("data/parquet/x_test_final_text.parquet").set_index("id")["clean_text"]
TOK = {"simple": re.compile(r"[a-zà-ÿœæ']+"), "no apostrophe": re.compile(r"[a-zà-ÿœæ]+"), "with hyphens": re.compile(r"[a-zà-ÿœæ'-]+")}
def score(text, lex, tok, use_mwe=False):
    toks = tok.findall(text.lower()); vals = []; i = 0
    while i < len(toks):
        if use_mwe and i + 1 < len(toks) and f"{toks[i]} {toks[i+1]}" in mwe:
            vals.append(mwe[f"{toks[i]} {toks[i+1]}"]); i += 2; continue
        if toks[i] in lex: vals.append(lex[toks[i]])
        i += 1
    return (np.mean(vals) if vals else np.nan, len(vals))
def report(name, s, lex, tok, use_mwe=False):
    r = [score(t, lex, tok, use_mwe) for t in T.reindex(s.id).fillna("")]
    m = np.array([a for a, _ in r]); n = np.array([b for _, b in r]); ok = ~np.isnan(m)
    print(f"[{name}] median recognised words {np.median(n):.0f} (org. {np.median(np.expm1(s.nrc_hit_count_log)):.0f}) | Pearson with nrc_V_mean {np.corrcoef(m[ok], s.nrc_V_mean.values[ok])[0,1]:.3f}")
    return m, n
en = X[X.source.isin(["uk_commons", "us_congress"])].sample(20000, random_state=0)
for k, tok in TOK.items():
    report(f"EN v2 {k}", en, uni, tok)
report("EN v2 simple + expressions", en, uni, TOK["simple"], True)
frs = X[X.source.isin(["assemblee", "senat"])].sample(20000, random_state=0)
print(f"French v2 lexicon built: {len(fr2)} words")
report("FR v2 translated lexicon (original text)", frs, fr2, TOK["simple"])
report("FR v2 translated lexicon, no apostrophe", frs, fr2, TOK["no apostrophe"])
