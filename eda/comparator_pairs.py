"""Calibrate the change-size comparator on every pair of our valence submissions that share the same calibration.

For each pair (A -> B): d = sqrt(2 (1 - r)) with r = Pearson(A, B) on the submitted files (same rows), dLB = LB(B) - LB(A),
efficiency = dLB / d. LB values are rounded to 0.01, so each efficiency carries +/- 0.007 / d of rounding noise.
Run: .venv/bin/python eda/comparator_pairs.py
"""
import numpy as np
import pandas as pd

from hk import config as C

SUB = C.ART_DIR / "submissions"
COL = "valence_chunks_weighted_mean"
LB = pd.read_csv(C.ART_DIR / "unsup_submissions.csv").set_index("name")["valence_lb"]
PAIRS = [  # (A, B, what changed) — ranking changes only, same scale/calibration
    ("s04_eb_sentence", "s05_negint_sentence", "négation + intensifieurs"),
    ("s05_negint_sentence", "s07_negintglove_sentence", "mélange GloVe (lex_glove)"),
    ("s07_negintglove_sentence", "s09_negintglovefr_composite", "2e mesure FR (texte d'origine)"),
    ("s09_negintglovefr_composite", "s10_fr2_composite", "racines FR + politesse + VADER"),
    ("s10_fr2_composite", "s11_swap_courtesyplus", "politesse C+ au lieu de VADER"),
    ("s10_fr2_composite", "s13_noglove_tuned", "sans GloVe, k=5, VADER 1,0"),
    ("s13_noglove_tuned", "s19_vaderfr", "VADER-FR"),
    ("s21b_calibrated_joint", "s24_distil30_calibrated", "distillation GloVe 30 %"),
    ("s24_distil30_calibrated", "s25_distil50_calibrated", "distillation GloVe 50 %"),
    ("s24_distil30_calibrated", "s26b_distil_heavy", "+ distillation texte (0,3/0,35/0,35)"),
    ("s25_distil50_calibrated", "s26b_distil_heavy", "GloVe 50 % -> GloVe 35 % + texte 35 %"),
    ("s26b_distil_heavy", "s33_distil_only", "base retirée (GloVe 0,5 + texte 0,5)"),
    ("s26b_distil_heavy", "s38_valence_short", "longueur −0,35 (après la sonde s37)"),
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
        rows.append({"paire": f"{a.split('_')[0]}->{b.split('_')[0]}", "changement": what, "spearman": rho,
                     "d": d, "dLB": dlb, "efficacite": dlb / d, "bruit_arrondi": 0.007 / d})
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    g = t[t.dLB > 0]
    print(f"\nefficacité : min {t.efficacite.min():+.3f}, max {t.efficacite.max():+.3f}, "
          f"médiane des gains {g.efficacite.median():+.3f}, médiane globale {t.efficacite.median():+.3f}")
    t.to_csv(C.ART_DIR / "reports" / "comparator_pairs.csv", index=False)


if __name__ == "__main__":
    main()
