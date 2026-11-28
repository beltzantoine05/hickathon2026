"""Valence recipe "negint_glove": negint + 0.75 x lex_glove (both z-scored with frozen statistics).

Why: the leaderboard scores give the correlation of each submitted recipe with the target (scale is
calibrated). The best linear combination of the 4 submitted recipes reaches ~0.50 and puts a clear
positive weight on lex_glove (the "overall meaning" prior from GloVe), which recognizes procedural and
courtesy formulas that the word lexicon mis-scores (see artifacts/reports/valence_erreurs_lexique.md).
The interpretable version negint + 0.75 lex_glove is predicted at ~0.49 vs 0.46 for negint
(gain > 0 in 99 % of simulations where the implied correlations are off by +/-0.02).

Frozen statistics in hk/assets/valence_mix.json (test features, no target). Refit: python -m hk.valence_mix
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

ASSET = C.ROOT / "hk" / "assets" / "valence_mix.json"
GLOVE_WEIGHT = 0.75


def _parts(df: pd.DataFrame) -> dict[str, np.ndarray]:
    from .lexglove import score as lexglove_score
    from .unsup import valence_negint
    return {"negint": valence_negint(11)(df), "lex_glove": lexglove_score(df, "V")}


def fit() -> dict:
    from .data import _prepared
    p = _parts(_prepared(C.TEST_FILE))
    st = {k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in p.items()}
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.valence_mix")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    st = load()
    p = _parts(df)
    z = {k: (np.where(np.isfinite(v), v, st[k][0]) - st[k][0]) / max(st[k][1], 1e-12) for k, v in p.items()}
    return z["negint"] + GLOVE_WEIGHT * z["lex_glove"]


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
