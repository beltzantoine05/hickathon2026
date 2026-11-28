"""Text signal "hot_share": share of tokens carrying a hot emotion (anger, fear, surprise) in NRC EmoLex.

Why: arousal implied correlations show lexicon VAD arousal hurts (rho ~0.2) while rhetoric / intensity carry
the signal; anger, fear and surprise are high-activation emotions, a different information from the VAD
arousal axis (Spearman 0.16 with nrc_A_mean, 0.31 with the composite; eda/arousal_hot_emotions.py).
Scored on the native text with NRC's translations: English for UK/US, French for the French chambers,
Italian otherwise (x_Italia has no source column).

Licence: NRC EmoLex must NOT be redistributed (README sec. 5) -> it lives in data/external/ (git-ignored),
is downloaded from the official site if absent, and if it cannot be found the signal is NaN (recipes then
treat it as neutral): the live assessment never fails because of the lexicon.
"""
from __future__ import annotations

import io
import re
import sys
import urllib.request
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

EXT = C.DATA_DIR / "external" / "NRC-Emotion-Lexicon"
URL = "https://saifmohammad.com/WebDocs/Lexicons/NRC-Emotion-Lexicon.zip"
HOT = ["anger", "fear", "surprise"]
TOKEN = re.compile(r"[a-zà-ÿœæ']+")
ENGLISH = {"uk_commons", "us_congress"}
FRENCH = {"assemblee", "senat"}


def _download() -> None:
    req = urllib.request.Request(URL, headers={"User-Agent": "curl/8"})
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req, timeout=8).read()))
    EXT.parent.mkdir(parents=True, exist_ok=True)
    z.extractall(EXT.parent)


@lru_cache(maxsize=1)
def load_lexicon() -> dict[str, set[str]] | None:
    """{language: set of hot words}, or None when the lexicon is unavailable (offline, no local copy)."""
    folder = EXT / "OneFilePerLanguage"
    try:
        if not (folder / "French-NRC-EmoLex.txt").exists():
            _download()
        out = {}
        for lang, col, fn in [("en", "English Word", "French-NRC-EmoLex.txt"),
                              ("fr", "French Word", "French-NRC-EmoLex.txt"),
                              ("it", "Italian Word", "Italian-NRC-EmoLex.txt")]:
            d = pd.read_csv(folder / fn, sep="\t", keep_default_na=False)
            words = d[col].str.lower().str.strip()
            hot = d[HOT].max(axis=1) > 0
            ok = hot & (words != "") & (words != "no translation") & ~words.str.contains(" ")
            out[lang] = set(words[ok])
        return out
    except Exception as e:  # noqa: BLE001 - any failure must degrade to a neutral signal, never crash inference
        print(f"WARNING hk.hot_emotions: NRC EmoLex unavailable ({type(e).__name__}); hot_share = NaN, "
              f"recipes using it fall back to neutral. Put the lexicon in {EXT}.", file=sys.stderr)
        return None


def hot_share(text: pd.Series, source: pd.Series | None) -> np.ndarray:
    """Hot-emotion words / tokens per speech, in the speech's language (NaN if the lexicon is unavailable)."""
    lex = load_lexicon()
    if lex is None:
        return np.full(len(text), np.nan)
    src = source.astype(str).to_numpy() if source is not None else np.full(len(text), "")
    out = np.empty(len(text))
    for i, (t, s) in enumerate(zip(text.fillna("").astype(str), src)):
        words = lex["en"] if s in ENGLISH else lex["fr"] if s in FRENCH else lex["it"]
        toks = TOKEN.findall(t.lower())
        out[i] = sum(w in words for w in toks) / max(len(toks), 1)
    return out
