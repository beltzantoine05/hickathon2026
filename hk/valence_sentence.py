"""Valence recipe "sentence model" built on negint (ml-strategist round 2, V3).

Hypothesis: the target reacts to context, not only to word averages (LB: negation/intensifier correction
gave +0.04). Sentence-level cues measured on the English text add: questions (challenging, critical
register: lower valence), negation density (lower), thanks (higher).

  score = z(negint) - 0.3 z(en_question_sentence_fraction) - 0.2 z(en_negation_density) + 0.2 z(en_thanks_density)

Means / stds frozen in hk/assets/valence_sentence.json (test features, no target).
Refit with ``python -m hk.valence_sentence``.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

ASSET = C.ROOT / "hk" / "assets" / "valence_sentence.json"
CUES = {"en_question_sentence_fraction": -0.3, "en_negation_density": -0.2, "en_thanks_density": 0.2}


def _parts(df: pd.DataFrame) -> dict[str, np.ndarray]:
    from .unsup import valence_negint
    out = {"negint": valence_negint(11)(df)}
    out.update({c: df[c].to_numpy(dtype="float64") for c in CUES})
    return out


def _z(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    x = np.where(np.isfinite(x), x, mu)
    return (x - mu) / max(sd, 1e-12)


def fit() -> dict:
    from .data import _prepared
    p = _parts(_prepared(C.TEST_FILE))
    st = {"z": {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in p.items()}}
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.valence_sentence")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    st = load()["z"]
    p = _parts(df)
    s = _z(p["negint"], *st["negint"])
    for c, w in CUES.items():
        s = s + w * _z(p[c], *st[c])
    return s


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
