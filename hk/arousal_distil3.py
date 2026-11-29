"""Arousal recipe "delex_distil3": s16 with a second meaning-only view, 1/3 each.

  score = (z(base) + z(GloVe distillation) + z(text distillation)) / 3
  base  = composite_delex with "!" ignored in UK/US        (hk/arousal_distil.py, as in s16)
  GloVe distillation = LightGBM GloVe(50) -> z(base)        (hk/arousal_distil.py, as in s16)
  text distillation  = TF-IDF + Ridge on the native words -> z(base), trained on train speeches (hk/arousal_text.py)

Why (ml-strategist audit, STATE): the GloVe view alone was worth ~1.07 x delex; the three views correlate ~0.88
with each other, so if the text view is as good as the GloVe one, averaging the three gains ~2 % in correlation.
Equal weights, fixed a priori. If text_distil is missing (asset absent), its z is 0 and the score is ~s16.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .arousal_distil import _base, _glove, load as load_distil


def _views(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-scores of the base score, the GloVe distillation and the text distillation (frozen statistics only)."""
    from .arousal_text import z_stats
    st = load_distil()
    zb = (_base(df) - st["z_base"][0]) / st["z_base"][1]
    zd = (st["model"].predict(_glove(df)) - st["z_distil"][0]) / st["z_distil"][1]
    t = df["text_distil"].to_numpy(dtype="float64") if "text_distil" in df.columns else np.full(len(df), np.nan)
    if np.isfinite(t).any():
        mu, sd = z_stats()
        zt = np.where(np.isfinite(t), (t - mu) / sd, 0.0)
    else:   # asset missing: text view neutral, score ~ s16 (never loads the asset)
        zt = np.zeros(len(df))
    return zb, zd, zt


def score(df: pd.DataFrame) -> np.ndarray:
    """s30: the three views, 1/3 each."""
    zb, zd, zt = _views(df)
    return (zb + zd + zt) / 3


def score_meaning(df: pd.DataFrame) -> np.ndarray:
    """s31 candidate: the two meaning-only views, 1/2 each, without the base score.

    After s30 (0.53), the implied-correlation algebra gives each distilled view ~1.07-1.12 x the base score, and
    the best mix puts ~0 weight on the base (eda: 0.30-0.55 GloVe / rest text). Equal weights, fixed a priori.
    If the text asset is missing, this is the GloVe view alone."""
    _, zd, zt = _views(df)
    return (zd + zt) / 2


def score_gen2(df: pd.DataFrame) -> np.ndarray:
    """s32 candidate: s30 with the second-generation text view (all train speeches, teacher = s16), 1/3 each.
    Falls back to the first-generation text view if text_distil2 is unavailable."""
    zb, zd, zt = _views(df)
    t = df["text_distil2"].to_numpy(dtype="float64") if "text_distil2" in df.columns else np.full(len(df), np.nan)
    if np.isfinite(t).any():
        from .arousal_text2 import z_stats
        mu, sd = z_stats()
        zt = np.where(np.isfinite(t), (t - mu) / sd, 0.0)
    return (zb + zd + zt) / 3
