"""One +0.10 probe per parliament -> optimal mean shift for that parliament, using the curvature measured with the
three Assemblée probes (s13 0.56 / s14 +0.10 0.51 / s15 -0.10 0.43): CCC(d) ~ c0 + b d + c d^2 with c ~ -9 for a
quarter-of-the-rows block. For a source probe at +0.10: b_s = (score - c0 - c*0.01) / 0.10 ; optimal shift = -b_s / (2c).
Usage: python eda/source_probe_solve.py <score senat> <score uk> <score us>"""
import sys
c0, cp, cm = 0.56, 0.51, 0.43
b_an = (cp - cm) / 0.2; c = (cp + cm - 2 * c0) / (2 * 0.01)
print(f"Assemblée : pente {b_an:+.2f}, courbure {c:.1f} -> décalage optimal {-b_an / (2 * c):+.3f}")
for name, sc in zip(("senat", "uk_commons", "us_congress"), map(float, sys.argv[1:4])):
    b = (sc - c0 - c * 0.01) / 0.10; d = -b / (2 * c)
    err = 0.005 / 0.10 / (2 * abs(c))
    print(f"{name:12s} score {sc:.2f} -> pente {b:+.2f}, décalage optimal {d:+.3f} (± {err:.3f} dû à l'arrondi), gain estimé {b * b / (-4 * c):+.4f}")
