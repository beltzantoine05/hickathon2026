"""Comparator for "will this candidate move the leaderboard?" — replaces the Spearman > 0.98 = invisible rule.

Spearman only says how similar two predictions are, not whether their DIFFERENCE points toward the target.
Size of the change between two standardized rankings: d = sqrt(2 (1 - r)), r = Pearson correlation.
Efficiency of a change = LB difference / d, measured on pairs of our own submissions with the same calibration.
Expected LB move of a new candidate = d x efficiency (range = min..max observed efficiency).
Valence pairs (LB known, experiments/comparator_pairs.py): efficiency -0.13 (s10 -> s11) to +0.19 (s07 -> s09), median gain +0.08; Spearman 0.98 ~ d 0.2 ~ +/-0.03.
Usage: compute r between the candidate and the current best (same calibration), then d, then d x [-0.13 ; +0.19].
"""
import numpy as np


def change_size(a: np.ndarray, b: np.ndarray) -> float:
    za, zb = (a - np.nanmean(a)) / np.nanstd(a), (b - np.nanmean(b)) / np.nanstd(b)
    return float(np.sqrt(2 * (1 - np.corrcoef(za, zb)[0, 1])))


def expected_move(a, b, eff_range=(-0.13, 0.19), eff_typical=0.08):
    d = change_size(a, b)
    return {"d": d, "min": d * eff_range[0], "max": d * eff_range[1], "typical_gain": d * eff_typical}
