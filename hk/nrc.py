"""Our own NRC VAD valence score, recomputed on the raw speech text (mentors allowed the downloaded lexicon).

The provided nrc_* features were computed by the organizers with NRC VAD v2.1 + multi-word expressions on an
English translation (we reproduce nrc_V_mean at r = 0.984 on UK/US speeches, eda/nrc_lexicon_check.py).
Recomputing it ourselves lets us change what the organizers' version gets wrong:
  * French speeches: a second measurement on the ORIGINAL text with a French v2 lexicon (French translation
    of each English word from the v1 package -> v2 score of the English word), combined with theirs;
  * courtesy / procedure words ("hon. Friend", "amendment", "Monsieur le ministre") are ignored;
  * negation scope runs to the end of the clause (punctuation) instead of a fixed window.

Lexicon files (NOT in git, non-commercial licence): data/external/ — run ``python -m hk.nrc download``.
Per-speech results are pure functions of the text: they generalize to any new test file.
"""
from __future__ import annotations

import re
import sys
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

EXT = C.DATA_DIR / "external"
URLS = {"v1": "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip",
        "v2": "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip"}
V2_FILE = EXT / "v2" / "NRC-VAD-Lexicon-v2.1" / "NRC-VAD-Lexicon-v2.1.txt"
FR_FILE = EXT / "v1" / "NRC-VAD-Lexicon" / "OneFilePerLanguage" / "French-NRC-VAD-Lexicon.txt"

TOKEN = re.compile(r"[a-zà-ÿœæ]+(?:'[a-z]+)?|[.!?;:,()]")
CLAUSE_END = set(".!?;:,()")
NEG_EN = {"not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "cannot", "without"}
NEG_FR = {"ne", "pas", "jamais", "rien", "aucun", "aucune", "sans", "ni", "personne"}
# honorifics and procedure: lexicon scores them, a reader (or a language model) does not read them as emotion
COURTESY = {"hon", "honourable", "honorable", "friend", "friends", "gentleman", "gentlemen", "lady", "ladies",
            "distinguished", "colleague", "colleagues", "member", "members", "speaker", "chairman", "chair",
            "president", "madam", "sir", "learned", "gallant", "esteemed", "right",
            "monsieur", "madame", "messieurs", "mesdames", "président", "présidente", "collègue", "collègues",
            "ministre", "cher", "chère", "chers", "chères", "honorables", "sénateur", "sénatrice", "député", "députée"}
PROCEDURE = {"amendment", "amendments", "bill", "clause", "order", "motion", "committee", "division", "quorum",
             "unanimous", "consent", "yield", "adjourn", "adjourned", "recess", "clerk", "reading",
             "amendement", "amendements", "commission", "article", "alinéa", "séance", "scrutin", "rapporteur",
             "favorable", "défavorable", "sagesse", "adopté", "adoptée", "défendu"}
MAX_SCOPE = 8
# "C+" : extended register list (thanks / praise formulas, UK & US titles, floor procedure) — words only, no scores
COURTESY_PLUS = {"thank", "thanks", "thanked", "thanking", "commend", "commended", "congratulate", "congratulations",
                 "grateful", "gratitude", "pleased", "pleasure", "welcome", "welcomed", "kind", "kindly", "appreciate",
                 "noble", "lord", "lords", "baroness", "baron", "minister", "secretary", "senator", "senators",
                 "representative", "congressman", "congresswoman", "gentlewoman", "chairwoman", "ranking", "majesty",
                 "vote", "votes", "voted", "voting", "resolution", "pursuant", "floor", "debate", "proceed", "proceedings",
                 "rule", "rules", "minutes", "seconds", "amend", "amended", "question", "questions", "point",
                 "remercie", "remercier", "remerciements", "félicite", "féliciter", "bienvenue", "plaisir", "vote", "votes"}


def download() -> None:
    """Download both official archives into data/external/ (each in its own folder) and unzip them."""
    import urllib.request
    for v, url in URLS.items():
        d = EXT / v
        d.mkdir(parents=True, exist_ok=True)
        z = d / url.rsplit("/", 1)[1]
        if not z.exists():  # the site answers 406 to Python's default User-Agent
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            z.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        with zipfile.ZipFile(z) as f:
            f.extractall(d)
    print(f"==> {EXT}")


@lru_cache(maxsize=1)
def lexicons() -> tuple[dict, dict, dict]:
    """(English unigrams, English multi-word expressions, French unigrams), valence mapped to [0, 1]."""
    if not V2_FILE.exists():
        raise FileNotFoundError(f"{V2_FILE} missing: run python -m hk.nrc download")
    v2 = pd.read_csv(V2_FILE, sep="\t", keep_default_na=False)
    v2["term"] = v2["term"].str.lower()
    v2["v"] = (v2["valence"] + 1) / 2
    uni = dict(zip(v2.loc[~v2.term.str.contains(" "), "term"], v2.loc[~v2.term.str.contains(" "), "v"]))
    mwe = dict(zip(v2.loc[v2.term.str.contains(" "), "term"], v2.loc[v2.term.str.contains(" "), "v"]))
    fr = pd.read_csv(FR_FILE, sep="\t", keep_default_na=False)
    fr["ew"], fr["fw"] = fr["English Word"].str.lower(), fr["French Word"].str.lower().str.strip()
    fr = fr[fr.ew.isin(uni) & ~fr.fw.str.contains(" ") & (fr.fw != "")]
    fr_uni = fr.assign(v=fr.ew.map(uni)).groupby("fw")["v"].mean().to_dict()
    return uni, mwe, fr_uni


@lru_cache(maxsize=1)
def _fr_stems() -> tuple:
    """French lexicon indexed by Snowball stem (NLTK, rule-based, no trained model): 'heureuses' -> 'heureux'."""
    from nltk.stem.snowball import FrenchStemmer
    stemmer = FrenchStemmer()
    _, _, fr_uni = lexicons()
    return stemmer, pd.Series(fr_uni).groupby(lambda w: stemmer.stem(w)).mean().to_dict()


@lru_cache(maxsize=200_000)
def _fr_stem_lookup(tok: str):
    stemmer, by_stem = _fr_stems()
    return by_stem.get(stemmer.stem(tok))


def _fr_lookup(tok: str, lex: dict, stem: bool = False):
    """French forms: try the token, then common inflection endings (plural, feminine)."""
    if tok in lex:
        return lex[tok]
    if stem:
        return _fr_stem_lookup(tok)
    for cut in ("s", "x", "e", "es"):
        if tok.endswith(cut) and len(tok) > len(cut) + 3 and tok[: -len(cut)] in lex:
            return lex[tok[: -len(cut)]]
    return None


def speech_scores(text: str, lang: str, skip_courtesy: bool = True, clause_negation: bool = True,
                  negation: bool = True, fr_stem: bool = False, extra_skip: frozenset = frozenset()) -> tuple[float, int]:
    """Mean valence of the lexicon words of one speech (negated words flipped around 0.5) and their count."""
    uni, mwe, fr_uni = lexicons()
    toks = TOKEN.findall(str(text).lower())
    neg_words = NEG_EN if lang == "en" else NEG_FR
    vals, i, scope = [], 0, 0
    while i < len(toks):
        t = toks[i]
        if t in CLAUSE_END:
            scope = 0
            i += 1
            continue
        is_neg = t in neg_words or t.endswith("n't") or (lang == "fr" and t.startswith("n'"))
        if is_neg and negation:
            scope = MAX_SCOPE if clause_negation else 4
            i += 1
            continue
        v, step = None, 1
        if lang == "en" and i + 1 < len(toks) and f"{t} {toks[i + 1]}" in mwe:
            v, step = mwe[f"{t} {toks[i + 1]}"], 2
        elif skip_courtesy and (t in COURTESY or t in PROCEDURE or t in extra_skip):
            v = None
        elif lang == "en":
            v = uni.get(t.replace("'s", ""))
        else:
            v = _fr_lookup(t.split("'")[-1], fr_uni, stem=fr_stem)
        if v is not None:
            vals.append(1 - v if scope > 0 else v)
        scope = max(scope - step, 0)
        i += step
    return (float(np.mean(vals)) if vals else np.nan, len(vals))


def score_frame(df: pd.DataFrame, **kw) -> pd.DataFrame:
    """Columns own_V (our valence) and own_n (words matched) for a frame holding clean_text and source."""
    src = df["source"].astype(str).to_numpy()
    out = [speech_scores(t, "fr" if s in ("assemblee", "senat") else "en", **kw)
           for t, s in zip(df["clean_text"].fillna(""), src)]
    return pd.DataFrame(out, columns=["own_V", "own_n"], index=df.index)


THANKS = {"thank", "thanks", "kind", "kindly", "grateful", "pleased", "welcome", "congratulate"}


@lru_cache(maxsize=1)
def _vader():
    """VADER (NLTK, rule-based lexicon + negation/booster/'but' rules) without courtesy and procedure words.
    Needs: pip install nltk ; python -c "import nltk; nltk.download('vader_lexicon')" (goes to ~/nltk_data)."""
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    va = SentimentIntensityAnalyzer()
    for w in list(va.lexicon):
        if w in COURTESY or w in PROCEDURE or w in THANKS:
            del va.lexicon[w]
    return va


def vader_frame(df: pd.DataFrame) -> pd.Series:
    """VADER compound score in [-1, 1] for English speeches (NaN for French ones)."""
    va = _vader()
    en = ~df["source"].astype(str).isin(("assemblee", "senat")).to_numpy()
    out = np.full(len(df), np.nan)
    texts = df["clean_text"].fillna("").to_numpy()
    for i in np.flatnonzero(en):
        out[i] = va.polarity_scores(str(texts[i]))["compound"]
    return pd.Series(out, index=df.index)




if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download()
