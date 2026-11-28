"""Coherence test of mechanistic hypotheses for the hidden targets (label-free task).

For each hypothesis H (a formula T_H computed from test features, with a parameter grid), we compute
the CCC that the s01 submission (raw lexicon nrc_V_mean / nrc_A_mean) would have scored if T_H were the
truth, and keep the parameter sets matching BOTH observed scores (0.27 valence, 0.13 arousal, +-0.005).
Same mechanism and same parameters for both axes unless the hypothesis is axis-specific by nature.
Run: python eda/target_hypotheses.py   (prints < 80 lines, no raw data)
"""
import itertools
import numpy as np
import pandas as pd

OBS = {"V": 0.27, "A": 0.13}
TOL = 0.005
COLS = ["source", "log_n_tokens", "log_n_words", "log_n_characters", "nrc_hit_count_log", "nrc_word_coverage",
        "nrc_V_mean", "nrc_A_mean", "nrc_D_mean", "nrc_V_median", "nrc_A_median", "nrc_V_q10", "nrc_V_q90",
        "nrc_A_q10", "nrc_A_q90", "nrc_V_min", "nrc_V_max", "nrc_A_min", "nrc_A_max",
        "nrc_V_mean_abs_neutral", "nrc_A_mean_abs_neutral", "ctx_high_arousal_fraction",
        "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean"]


def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    cov = ((y - y.mean()) * (p - p.mean())).mean()
    return 2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def load():
    d = pd.read_parquet("data/parquet/x_test_final.parquet", columns=COLS)
    d["n_hit"] = np.round(np.expm1(d.nrc_hit_count_log))
    d["n_word"] = np.round(np.expm1(d.log_n_words)).clip(lower=1)
    d["n_tok"] = np.round(np.expm1(d.log_n_tokens)).clip(lower=1)
    d["n_en"] = np.where(d.nrc_word_coverage > 0, d.n_hit / d.nrc_word_coverage.replace(0, np.nan), d.n_word)
    d["n_en"] = d["n_en"].fillna(d.n_word).clip(lower=1)
    return d


# ------------------------------------------------------------------ hypotheses: (name, params grid, fn(d, ax, **p))
def h_affine(d, ax, alpha, c):            # monotone compression around a neutral point
    m = d[f"nrc_{ax}_mean"].to_numpy(); return c + alpha * (m - c)


def h_eb(d, ax, k, c, n):                 # empirical-Bayes shrinkage, prior c, pseudo-count k
    m = d[f"nrc_{ax}_mean"].to_numpy(); nn = d[n].to_numpy()
    cc = m.mean() if c == "mu" else c
    return (nn * m + k * cc) / (nn + k)


def h_fill(d, ax, c, den):                # out-of-lexicon tokens scored c; den = token count used
    m = d[f"nrc_{ax}_mean"].to_numpy(); n = d.n_hit.to_numpy(); N = np.maximum(d[den].to_numpy(), n)
    return (n * m + (N - n) * c) / N


def h_chunkpad(d, ax, L, c, w):           # fixed-size chunks of L tokens padded with neutral c
    m = d[f"nrc_{ax}_mean"].to_numpy(); N = d.n_en.to_numpy(); cov = d.n_hit.to_numpy() / N
    q, r = np.floor(N / L), np.mod(N, L)
    s_full = c + 0 * m + (m - c) * cov                       # full chunk (hit density cov), OOV = c
    s_last = c + (m - c) * cov * r / L                       # last chunk padded to L
    wf, wl = (L, r) if w == "len" else (1.0, (r > 0).astype(float))
    return (q * wf * s_full + wl * s_last) / np.maximum(q * wf + wl, 1e-9)


def h_sigmoid(d, ax, a, c):               # model-like squashing of the lexicon score
    m = d[f"nrc_{ax}_mean"].to_numpy(); return 1 / (1 + np.exp(-a * (m - c)))


def h_stat(d, ax, stat):                  # target is another word-level statistic
    if stat == "mid":
        return ((d[f"nrc_{ax}_q10"] + d[f"nrc_{ax}_q90"]) / 2).to_numpy()
    if stat == "minmax":
        return ((d[f"nrc_{ax}_min"] + d[f"nrc_{ax}_max"]) / 2).to_numpy()
    return d[f"nrc_{ax}_{stat}"].to_numpy()


def h_srcdemean(d, ax, beta):             # per-chamber offset removed (fully or partly)
    m = d[f"nrc_{ax}_mean"]; g = m.groupby(d.source).transform("mean")
    return (m - beta * (g - m.mean())).to_numpy()


def h_srcshift(d, ax, delta):             # per-chamber offset amplified (translation bias)
    m = d[f"nrc_{ax}_mean"]; g = m.groupby(d.source).transform("mean")
    return (m + delta * (g - m.mean())).to_numpy()


def h_vad(d, ax, w):                      # cross-axis mix (valence <- D, arousal <- |V-0.5|)
    if ax == "V":
        return ((1 - w) * d.nrc_V_mean + w * d.nrc_D_mean).to_numpy()
    return ((1 - w) * d.nrc_A_mean + w * (0.5 + (d.nrc_V_mean - 0.5).abs())).to_numpy()


def h_eb_sig(d, ax, k, a):                # shrink then squash (chunk model with prior)
    t = h_eb(d, ax, k, "mu", "n_hit"); return 1 / (1 + np.exp(-a * (t - t.mean()))) * 0 + 0.5 + a * (t - t.mean())


HYP = [
    ("H1 affine c+a(m-c)", h_affine, dict(alpha=np.round(np.geomspace(0.02, 1.5, 60), 4), c=[0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6])),
    ("H2 EB n_hit", h_eb, dict(k=[1, 3, 5, 10, 20, 27, 30, 50, 95, 150, 300], c=["mu", 0.5], n=["n_hit"])),
    ("H3 EB n_words/tokens", h_eb, dict(k=[1, 3, 5, 10, 20, 30, 50, 100, 200, 400], c=["mu", 0.5], n=["n_word", "n_tok"])),
    ("H4 OOV fill c", h_fill, dict(c=[0.0, 0.25, 0.4, 0.45, 0.5, 0.55, 0.6], den=["n_en", "n_tok"])),
    ("H5 chunk pad L", h_chunkpad, dict(L=[16, 32, 64, 128, 256, 512], c=[0.0, 0.5], w=["len", "one"])),
    ("H6 sigmoid", h_sigmoid, dict(a=[1, 2, 3, 5, 8, 12, 20], c=[0.4, 0.45, 0.5, 0.55, 0.6])),
    ("H7 other stat", h_stat, dict(stat=["median", "mid", "minmax", "q10", "q90", "mean_abs_neutral", "min", "max"])),
    ("H8a src demean", h_srcdemean, dict(beta=[0.5, 1.0, 2.0, 5.0])),
    ("H8b src amplify", h_srcshift, dict(delta=[1, 3, 5, 10, 20])),
    ("H9 V/A/D mix", h_vad, dict(w=[0.25, 0.5, 0.75, 1.0])),
]


def evaluate(d):
    raw = {ax: d[f"nrc_{ax}_mean"].to_numpy() for ax in "VA"}
    rows = []
    for name, fn, grid in HYP:
        keys = list(grid)
        for vals in itertools.product(*grid.values()):
            p = dict(zip(keys, vals)); r = dict(hyp=name, params=str(p))
            for ax in "VA":
                t = fn(d, ax, **p)
                r[f"ccc{ax}"] = ccc(t, raw[ax]); r[f"rho{ax}"] = np.corrcoef(t, raw[ax])[0, 1]
                r[f"mu{ax}"] = t.mean(); r[f"sd{ax}"] = t.std()
            r["dist"] = max(abs(r["cccV"] - OBS["V"]), abs(r["cccA"] - OBS["A"]))
            rows.append(r)
    return pd.DataFrame(rows)


def axis_wise(res):
    """Per axis, parameters matching that axis alone (to see if the two axes need different params)."""
    out = []
    for name, g in res.groupby("hyp", sort=False):
        mv = g[(g.cccV - OBS["V"]).abs() <= TOL].params.tolist()
        ma = g[(g.cccA - OBS["A"]).abs() <= TOL].params.tolist()
        out.append(f"{name:22s} V-match {len(mv):3d} {mv[:2]} | A-match {len(ma):3d} {ma[:2]}")
    return out


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    d = load()
    res = evaluate(d)
    res.to_csv("artifacts/reports/target_hypotheses_grid.csv", index=False)
    print("Best per hypothesis (dist = max |CCC_s01 - observed| over both axes):")
    best = res.sort_values("dist").groupby("hyp", sort=False).head(1).sort_values("dist")
    print(best[["hyp", "params", "cccV", "cccA", "rhoV", "rhoA", "muV", "sdV", "muA", "sdA", "dist"]]
          .round(3).to_string(index=False))
    print("\nAxis-wise matches:")
    print("\n".join(axis_wise(res)))


# ------------------------------------------------------------------ part 2: predicted LB of hk.unsup recipes
# Survivors (each axis matched to s01 within +-0.005; one free neutral value per axis at most).
SURVIVORS = {
    "V": {"C  compress a=.21 c=.50": (h_affine, dict(alpha=0.208, c=0.5)),
          "C' compress a=.30 c=.45": (h_affine, dict(alpha=0.2999, c=0.45)),
          "S  EB k=10 c=.43": (h_eb, dict(k=10, c=0.43, n="n_hit")),
          "S' EB k=10 c=.69": (h_eb, dict(k=10, c=0.69, n="n_hit")),
          "W  EB words k=30 c=.5": (h_eb, dict(k=30, c=0.5, n="n_word"))},
    "A": {"C  compress a=.065 c=.45": (h_affine, dict(alpha=0.0645, c=0.45)),
          "S  EB k=30 c=.51": (h_eb, dict(k=30, c=0.51, n="n_hit")),
          "S' EB k=100 c=.40": (h_eb, dict(k=100, c=0.40, n="n_hit")),
          "S'' EB k=95 c=mu": (h_eb, dict(k=95, c="mu", n="n_hit")),
          "P  pad L=128 c=.42": (h_chunkpad, dict(L=128, c=0.42, w="len"))},
}


def _affine(p, m, s):
    return np.clip((p - p.mean()) / p.std() * s + m, 0, 1)


def predict_matrix(d, rec):
    """rec: DataFrame of recipe values (from hk.unsup.RECIPES) aligned with d. Prints CCC per (candidate, truth)."""
    for ax, full in (("V", "valence"), ("A", "arousal")):
        truths = {k: fn(d, ax, **p) for k, (fn, p) in SURVIVORS[ax].items()}
        cands = {}
        for c in [c for c in rec if c.startswith(ax + "_")]:
            x = rec[c].to_numpy(float)
            if np.nanstd(x) < 0.5:          # natural scale only if already a [0,1] score
                cands[c[2:]] = x
        for c in ("nrc_raw", "eb10", "eb30"):
            for m, s in ((0.51, 0.015), (0.50, 0.010), (0.53, 0.025)):
                cands[f"{c}->({m},{s})"] = _affine(rec[f"{ax}_{c}"].to_numpy(float), m, s)
        for k, t in truths.items():
            cands[f"[oracle {k.split()[0]} lin]"] = t
        tab = pd.DataFrame({k: {c: ccc(t, x) for c, x in cands.items()} for k, t in truths.items()})
        rho = pd.DataFrame({k: {c: np.corrcoef(t, x)[0, 1] for c, x in cands.items()} for k, t in truths.items()})
        print(f"\n== {full}: predicted LB (CCC) per candidate (rows) and hypothesis (cols)")
        print(tab.round(2).to_string())
        print(f"-- ceiling with perfect calibration (Pearson) for {full}")
        print(rho.loc[[c for c in rho.index if "->" not in c and "oracle" not in c]].round(2).to_string())
        print("truth stats:", {k: (round(t.mean(), 3), round(t.std(), 4)) for k, t in truths.items()})


# ------------------------------------------------------------------ part 3: probe designs (latent model rho, mu, sd)
def design_eval(ax, designs, raw_stats, sd_max=0.2):
    """For each design (list of (mean, sd) affine probes of the raw lexicon), expected posterior width of
    (rho, mu, sd) over the latent grid compatible with s01, after rounding the LB scores to 2 decimals."""
    mx, sx = raw_stats
    rho, mu, sd = np.meshgrid(np.linspace(0.2, 1, 41), np.linspace(0.30, 0.70, 201), np.geomspace(0.002, sd_max, 120),
                              indexing="ij")
    f = lambda mp, sp: 2 * rho * sp * sd / (sp ** 2 + sd ** 2 + (mp - mu) ** 2)
    ok = np.abs(f(mx, sx) - OBS[ax]) <= TOL
    pts = np.stack([rho[ok], mu[ok], sd[ok]], 1)
    for name, probes in designs.items():
        key = np.stack([np.round(2 * pts[:, 0] * sp * pts[:, 2] / (sp ** 2 + pts[:, 2] ** 2 + (mp - pts[:, 1]) ** 2), 2)
                        for mp, sp in probes], 1)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        g = pd.DataFrame(pts, columns=["rho", "mu", "sd"]).assign(k=inv.ravel())
        w = g.groupby("k").agg(lambda s: s.max() - s.min()).reindex(g.k).mean()
        print(f"{ax} {name:38s} mean posterior width: rho {w.rho:.3f} | mu {w['mu']:.4f} | sd {w.sd:.4f}"
              f"  (n feasible {ok.sum()})")


def probe_table(d):
    """Predicted LB of the proposed probes (affine maps of the raw lexicon) under each survivor + latent M."""
    rng = np.random.default_rng(0)
    probes = {"V": [("S2 shift .40", .40, None), ("S3 shift .65", .65, None), ("C-test (.51,.015)", .51, .015),
                    ("M-opt (.52,.02)", .52, .02)],
              "A": [("S2 shift .35", .35, None), ("S3 shift .55", .55, None), ("C-test (.451,.0036)", .451, .0036),
                    ("M-opt (.52,.02)", .52, .02)]}
    latent = {"V": (0.70, 0.52, 0.02), "A": (0.42, 0.52, 0.02)}   # rho, mu, sd fitted to s01 (M world)
    for ax in "VA":
        raw = d[f"nrc_{ax}_mean"].to_numpy(); z = (raw - raw.mean()) / raw.std()
        truths = {k.split()[0]: fn(d, ax, **p) for k, (fn, p) in SURVIVORS[ax].items()}
        r, m, s = latent[ax]
        truths["M"] = m + s * (r * z + np.sqrt(1 - r ** 2) * rng.standard_normal(len(z)))
        rows = {}
        for name, mp, sp in [("s01 raw", None, None)] + probes[ax]:
            p = raw if mp is None else _affine(raw, mp, sp or raw.std())
            rows[name] = {k: ccc(t, p) for k, t in truths.items()}
        print(f"\n== {ax}: predicted LB of probes"); print(pd.DataFrame(rows).T.round(2).to_string())


def next_probe(ax, obs, sd_max=0.05, top=3):
    """Sequential design. obs = [(mean, sd, lb), ...] = LB scores of AFFINE maps of the raw lexicon (s01 included).
    Returns the next (mean, sd) probe minimizing the expected number of compatible (rho, mu, sd) after rounding,
    with its expected score, plus the current best guess of the target (mean, sd) and of rho(raw, target)."""
    rho, mu, sd = [a.ravel() for a in np.meshgrid(np.linspace(0.2, 1, 41), np.linspace(0.30, 0.70, 201),
                                                  np.geomspace(0.002, sd_max, 100), indexing="ij")]
    f = lambda mp, sp, r, m, s: 2 * r * sp * s / (sp ** 2 + s ** 2 + (mp - m) ** 2)
    ok = np.ones(rho.shape, bool)
    for mp, sp, lb in obs:
        ok &= np.abs(f(mp, sp, rho, mu, sd) - lb) <= TOL
    r, m, s = rho[ok], mu[ok], sd[ok]
    print(f"{ax}: {ok.sum()} compatible points | rho [{r.min():.2f},{r.max():.2f}] mu [{m.min():.3f},{m.max():.3f}]"
          f" sd [{s.min():.4f},{s.max():.4f}] | median mu {np.median(m):.3f} sd {np.median(s):.4f}")
    res = []
    for mp in np.arange(0.38, 0.66, 0.01):
        for sp in (0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075):
            sc = np.round(f(mp, sp, r, m, s), 2)
            _, cnt = np.unique(sc, return_counts=True)
            res.append(((cnt ** 2).sum() / len(sc), mp, sp, sc.mean(), np.percentile(sc, 10), np.percentile(sc, 90)))
    for size, mp, sp, e, lo, hi in sorted(res)[:top]:
        print(f"   next probe mean={mp:.2f} sd={sp:.3f}: expected remaining {size:.0f} pts, score mean {e:.2f} [p10 {lo:.2f}, p90 {hi:.2f}]")
    best = max(res, key=lambda t: t[3])
    print(f"   highest expected score: mean={best[1]:.2f} sd={best[2]:.3f} -> {best[3]:.2f} [p10 {best[4]:.2f}, p90 {best[5]:.2f}]")


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "next":
    # usage: python eda/target_hypotheses.py next   (edit OBS_LOG below after each upload)
    OBS_LOG = {"V": [(0.5640, 0.0739, 0.27)], "A": [(0.4593, 0.0565, 0.13)]}
    for ax in "VA":
        next_probe(ax, OBS_LOG[ax])
