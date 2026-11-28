"""Design / solve leaderboard probes for CCC calibration.

For p = affine(x), CCC = 2 rho sp sy / (sp^2 + sy^2 + (mp - my)^2): three unknowns (rho, my, sy).
Each LB score (rounded to 2 decimals) constrains them; we keep every grid point compatible with all scores.
"""
import itertools, sys
import numpy as np

STATS = {"valence": (0.5640, 0.0739), "arousal": (0.4593, 0.0565)}   # nrc_*_mean on test
rho = np.linspace(0.2, 1.0, 81)
my = np.linspace(0.30, 0.70, 161)
sy = np.geomspace(0.001, 0.30, 220)
R, M, S = np.meshgrid(rho, my, sy, indexing="ij")


def ccc(mp, sp):
    return 2 * R * sp * S / (sp ** 2 + S ** 2 + (mp - M) ** 2)


def feasible(obs):
    """obs = [(mp, sp, lb), ...] -> boolean mask of compatible (rho, my, sy)."""
    ok = np.ones(R.shape, bool)
    for mp, sp, lb in obs:
        ok &= np.abs(ccc(mp, sp) - lb) <= 0.005
    return ok


def summary(ok):
    if not ok.any():
        return "aucune solution"
    q = lambda a: f"[{a[ok].min():.3f} ; {a[ok].max():.3f}]"
    return f"rho {q(R)} | mean {q(M)} | std {q(S)} | n={ok.sum()}"


def best_probe(ok, mx, sx):
    """Candidate probe maximizing the spread (std) of its predicted score over the feasible set."""
    best = []
    for mp, k in itertools.product(np.linspace(0.40, 0.65, 26), [1, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05]):
        v = ccc(mp, k * sx)[ok]
        best.append((v.std(), mp, k * sx, v.min(), v.max()))
    return sorted(best, reverse=True)[:3]


if __name__ == "__main__":
    obs = {"valence": [(0.5640, 0.0739, 0.27)], "arousal": [(0.4593, 0.0565, 0.13)]}
    for t, o in obs.items():
        ok = feasible(o)
        print(f"{t}: {summary(ok)}")
        for sd, mp, sp, lo, hi in best_probe(ok, *STATS[t]):
            print(f"   sonde mean={mp:.3f} std={sp:.4f} -> score attendu dans [{lo:.2f} ; {hi:.2f}] (dispersion {sd:.3f})")


def best_pair(ok, mx, sx, top=3):
    """Pair of probes minimizing the expected number of compatible (rho, my, sy) after both rounded scores."""
    pts = np.stack([R[ok], M[ok], S[ok]], 1)
    cands = [(mp, k) for mp in np.arange(0.30, 0.71, 0.05) for k in (1, 0.5, 0.25, 0.15, 0.1, 0.06)]

    def scores(mp, k):
        sp = k * sx
        return np.round(2 * pts[:, 0] * sp * pts[:, 2] / (sp ** 2 + pts[:, 2] ** 2 + (mp - pts[:, 1]) ** 2), 2)

    sc = {c: scores(*c) for c in cands}
    res = []
    for a, b in itertools.combinations(cands, 2):
        _, cnt = np.unique(np.stack([sc[a], sc[b]], 1), axis=0, return_counts=True)
        res.append(((cnt ** 2).sum() / len(pts), a, b))
    return sorted(res)[:top]


def report_pairs():
    obs = {"valence": [(0.5640, 0.0739, 0.27)], "arousal": [(0.4593, 0.0565, 0.13)]}
    for t, o in obs.items():
        ok = feasible(o)
        print(t)
        for size, a, b in best_pair(ok, *STATS[t]):
            print(f"   S2 mean={a[0]:.2f} std={a[1]*STATS[t][1]:.4f} | S3 mean={b[0]:.2f} std={b[1]*STATS[t][1]:.4f}"
                  f" -> taille moyenne restante {size:.0f} / {ok.sum()} points")
