"""Calibrate the change-size comparator on every pair of our valence submissions that share the same calibration.

For each pair (A -> B): d = sqrt(2 (1 - r)) with r = Pearson(A, B) on the submitted files (same rows), dLB = LB(B) - LB(A),
efficiency = dLB / d. LB values are rounded to 0.01, so each efficiency carries +/- 0.007 / d of rounding noise.
Run: PYTHONPATH=. python experiments/comparator_pairs.py  (needs the submitted files in artifacts/submissions/)
"""
import numpy as np
import pandas as pd

from hk import config as C

SUB = C.ART_DIR / "submissions"
COL = "valence_chunks_weighted_mean"
LB = pd.read_csv(C.ART_DIR / "unsup_submissions.csv").set_index("name")["valence_lb"]
PAIRS = [  # (A, B, what changed) — ranking changes only, same scale/calibration
    ("s04_eb_sentence", "s05_negint_sentence", "negation + intensifiers"),
    ("s05_negint_sentence", "s07_negintglove_sentence", "GloVe prior blended in"),
    ("s07_negintglove_sentence", "s09_negintglovefr_composite", "second French measure (original text)"),
    ("s09_negintglovefr_composite", "s10_fr2_composite", "French stems + courtesy filter + VADER"),
    ("s10_fr2_composite", "s11_swap_courtesyplus", "extended courtesy list instead of VADER"),
    ("s10_fr2_composite", "s13_noglove_tuned", "no GloVe, k=5, VADER 1.0"),
    ("s13_noglove_tuned", "s19_vaderfr", "VADER-FR"),
    ("s21b_calibrated_joint", "s24_distil30_calibrated", "GloVe distillation 30%"),
    ("s24_distil30_calibrated", "s25_distil50_calibrated", "GloVe distillation 50%"),
    ("s24_distil30_calibrated", "s26b_distil_heavy", "+ text distillation (0.3/0.35/0.35)"),
    ("s25_distil50_calibrated", "s26b_distil_heavy", "GloVe 50% -> GloVe 35% + text 35%"),
    ("s26b_distil_heavy", "s33_distil_only", "base removed (GloVe 0.5 + text 0.5)"),
    ("s26b_distil_heavy", "s38_valence_short", "length -0.35 (after probe s37)"),
]


def load(name):
    return pd.read_csv(SUB / f"{name}.csv", usecols=["id", COL]).set_index("id")[COL]


def main():
    rows = []
    for a, b, what in PAIRS:
        pa, pb = load(a), load(b)
        pb = pb.reindex(pa.index)
        r = np.corrcoef(pa, pb)[0, 1]
        rho = pa.rank().corr(pb.rank())
        d = np.sqrt(2 * (1 - r))
        dlb = LB[b] - LB[a]
        rows.append({"pair": f"{a.split('_')[0]}->{b.split('_')[0]}", "change": what, "spearman": rho,
                     "d": d, "dLB": dlb, "efficiency": dlb / d, "rounding_noise": 0.007 / d})
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    g = t[t.dLB > 0]
    print(f"\nefficiency: min {t.efficiency.min():+.3f}, max {t.efficiency.max():+.3f}, "
          f"median of gains {g.efficiency.median():+.3f}, overall median {t.efficiency.median():+.3f}")
    t.to_csv(C.ART_DIR / "reports" / "comparator_pairs.csv", index=False)


if __name__ == "__main__":
    main()
