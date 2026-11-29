"""Assemblée nationale session formulas: hand-written English translations scored with our English lexicon pipeline.

Why: 40 formulas cover ~20 % of Assemblée rows ("La parole est à M. X." alone 5 %). The organizers' evaluator reads
an English translation; the lexicon mean is wrong on these short sentences ("C'est faux !" scores 0.70 = positive)
and our shrinkage flattens them. Here each formula gets the score of OUR translation through our English NRC
pipeline (courtesy/procedure filter, clause negation) — a rule table written by hand, no model, no training.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

NAME = re.compile(r"\b(m\.|mme|monsieur|madame)\s+[\w\-éèêëàâîïôöûüç']+(\s+[\w\-éèêëàâîïôöûüç']+)?")
# (normalized French formula as a regex, our English translation)
FORMULAS = [
    (r"la parole est à <nom>\.", "Mr Smith has the floor."),
    (r"la parole est à <nom>,? pour soutenir l'amendement n[o°] <n>( rectifié)?\.", "Mr Smith has the floor to move amendment number 12."),
    (r"la parole est à <nom> (délégué|déléguée|général|générale|rugy)\.", "The minister has the floor."),
    (r"la parole est à <nom> de la commission des finances\.", "The chairman of the finance committee has the floor."),
    (r"la parole est à <nom>,? pour un rappel au règlement\.", "Mr Smith has the floor on a point of order."),
    (r"la parole est à <nom>,? pour le groupe .*\.", "Mr Smith has the floor for his group."),
    (r"je suis saisie? d'un amendement n[o°] <n>\. la parole est à <nom>\.", "I have received amendment number 12. Mr Smith has the floor."),
    (r"très bien !", "Very good!"),
    (r"eh oui !", "Oh yes!"),
    (r"défavorable\.", "Unfavourable."),
    (r"exactement !", "Exactly!"),
    (r"il a raison !", "He is right!"),
    (r"c'est faux !", "That is false!"),
    (r"voici le résultat du scrutin.*", "Here is the result of the vote: number of voters, votes cast, majority."),
    (r"mais non !", "Of course not!"),
    (r"oui, <nom>\.", "Yes, Mr Smith."),
    (r"ah !", "Ah!"),
    (r"oh !", "Oh!"),
    (r"quel est l'avis de la commission sur ces amendements( identiques)? \?", "What is the committee's opinion on these amendments?"),
    (r"je le retire\.", "I withdraw it."),
    (r"et alors \?", "So what?"),
    (r"merci, <nom>\.", "Thank you, Mr Smith."),
    (r"je demande la parole pour un rappel au règlement\.", "I ask for the floor on a point of order."),
    (r"l'amendement (n[o°] <n> de <nom> )?est défendu\.", "The amendment is moved."),
    (r"défendu !", "Moved!"),
    (r"je mets aux voix l'amendement n[o°] <n>\.", "I put amendment number 12 to the vote."),
    (r"je mets aux voix l'amendement n[o°] <n>\. \(l'amendement n'est pas adopté\.\)", "I put amendment number 12 to the vote. (The amendment is not adopted.)"),
    (r"mais si !", "Yes it is!"),
    (r"c'est scandaleux !", "This is outrageous!"),
    (r"cela n'a rien à voir !", "That has nothing to do with it!"),
    (r"je retire l'amendement\.", "I withdraw the amendment."),
]
_COMPILED = [(re.compile(f"^{p}$"), t) for p, t in FORMULAS]

# Communicative function of each formula (hand-written rule table, same order as FORMULAS) -> value on the
# lexicon-mean scale (mean ~0.56): procedure = neutral, approval > mean, disagreement < mean. No model, no training.
CLASS_VALUE = {"procedure": 0.561, "approval": 0.70, "approval+": 0.80, "disagreement": 0.40, "disagreement+": 0.30}
CLASSES = ["procedure", "procedure", "procedure", "procedure", "procedure", "procedure", "procedure",
           "approval+", "approval", "disagreement", "approval", "approval", "disagreement", "procedure",
           "disagreement", "approval", "procedure", "procedure", "procedure", "procedure", "disagreement",
           "approval+", "procedure", "procedure", "procedure", "procedure", "procedure", "procedure",
           "disagreement+", "disagreement", "procedure"]
assert len(CLASSES) == len(FORMULAS)


def match_class(text: pd.Series) -> np.ndarray:
    """Function-based value of the matched formula (NaN when the speech is not a known formula)."""
    norm = normalize(text).to_numpy()
    out = np.full(len(norm), np.nan)
    for i, s in enumerate(norm):
        for (rx, _), c in zip(_COMPILED, CLASSES):
            if rx.match(s):
                out[i] = CLASS_VALUE[c]
                break
    return out


def normalize(text: pd.Series) -> pd.Series:
    t = text.fillna("").astype(str).str.strip().str.lower()
    t = t.str.replace(NAME, "<nom>", regex=True).str.replace(r"\d+", "<n>", regex=True)
    return t.str.replace(r"\s+", " ", regex=True)


@lru_cache(maxsize=1)
def formula_scores() -> list[float]:
    """English-pipeline valence of each translation (NaN if no lexicon word: neutral handled by the caller)."""
    from . import nrc
    return [nrc.speech_scores(t, "en", skip_courtesy=True)[0] for _, t in _COMPILED]


def match(text: pd.Series) -> np.ndarray:
    """Valence of the matched formula for each speech (NaN when the speech is not a known formula)."""
    norm = normalize(text).to_numpy()
    scores = formula_scores()
    out = np.full(len(norm), np.nan)
    for i, s in enumerate(norm):
        for (rx, _), v in zip(_COMPILED, scores):
            if rx.match(s):
                out[i] = v if np.isfinite(v) else 0.5
                break
    return out
