"""Arousal structural audit: implied rho of the composite's non-lexicon part (cues+heat+calm) and of
re-weighted composites, using the RB posterior of eda/arousal_span_final.py; length-bin spread of s13.
Run: .venv/bin/python eda/arousal_structural.py"""
import json, sys; from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["x"]; import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf): exec(open(ROOT / "eda/arousal_span_final.py").read())
zc = json.load(open(ROOT / "hk/assets/arousal_composite.json"))["zc"]
Bs = Bd[NB].to_numpy(); mu, sd = Bs.mean(0), Bs.std(0)
comp_raw_sd = Bd["comp"].std()
# composite = mean of 5 z-components; z(lex)~eb, z(semantic)~lexg (basis z-scored)
def vec(x):  # project any series on the basis (z units) -> weights
    xz = (x - x.mean()) / x.std(); w, *_ = np.linalg.lstsq(B, xz, rcond=None); r2 = 1 - ((xz - B @ w) ** 2).mean(); return w, r2
Z = pd.DataFrame(B, columns=NB)
nonlex = 5 * Z["comp"] * 1.0 - Z["eb"] - Z["lexg"]   # approx (comp z-scale unknown factor; check r2)
resid = Z["comp"] - Z[["eb", "lexg"]] @ np.linalg.lstsq(Z[["eb", "lexg"]].to_numpy(), Z["comp"].to_numpy(), rcond=None)[0]
tests = {"nonlex(5c-eb-lexg)": nonlex, "comp_resid_on_lex": resid}
for k, x in tests.items():
    w, r2 = vec(x.to_numpy()); r = RB[:, 2:] @ w / np.sqrt(w @ C @ w)
    print(f"{k:22s} r2={r2:.3f} implied rho median {np.median(r):+.3f} [{np.percentile(r,10):+.3f},{np.percentile(r,90):+.3f}]")
# reweightings of comp parts: comp + a*eb + b*lexg directions
for a, b in [(-1,0),(0,-1),(-1,-1),(0,1),(-1,1),(-2,1)]:
    w = wd * 0 + e["comp"] * 5 + a * e["eb"] + b * e["lexg"]
    r = RB[:, 2:] @ w / np.sqrt(w @ C @ w); c = ccc(r, RB[:, 0], RB[:, 1]); g = c - res["s13 delex"]
    print(f"5comp{a:+d}eb{b:+d}lexg  rho {np.median(r):.3f} ccc {np.median(c):.3f} P(g>=.03) {np.mean(g>=.03):.2f}")
X = pd.read_parquet(ROOT / "data/parquet/x_test_final.parquet", columns=["nrc_hit_count_log", "source"])
n = np.expm1(X["nrc_hit_count_log"].to_numpy()); s13 = U["s13"].to_numpy()
bins = pd.cut(n, [-1, 2, 5, 10, 30, 100, 1e9])
print(pd.DataFrame({"s13": s13, "b": bins}).groupby("b", observed=True)["s13"].agg(["size", "mean", "std"]).round(3).T)
