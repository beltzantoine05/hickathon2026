"""Label-free scoring: there is no y_train, the leaderboards (Lin's CCC) are the only feedback.

A *recipe* is a named function ``df -> score`` built from the provided features. A submission
combines one recipe per target, optionally rescaled to a given mean / std (CCC penalizes a
wrong location and scale, not only a wrong ranking). Each submission file holds both columns,
so the same file can be uploaded to the Valence and the Arousal leaderboards.

Commands:
  python -m hk.unsup list                                  recipes available
  python -m hk.unsup compare --target valence              correlations between recipes on test
  python -m hk.unsup make --valence nrc_raw --arousal nrc_raw [--v-scale M,S] [--a-scale M,S] --name s01_nrc_raw
  python -m hk.unsup record --name s01_nrc_raw --valence-lb 0.27 --arousal-lb 0.13
  python -m hk.unsup status                                submission log + remaining budget
  python -m hk.unsup predict --name s01_nrc_raw --file sample_x_test.csv --out preds.csv   (live assessment path)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from .data import _load, _prepared
from .preprocess import load_stats  # noqa: F401  (frozen stats are part of the inference path)

TARGET_COLS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
LOG = C.ART_DIR / "unsup_submissions.csv"
SPEC_DIR = C.ROOT / "hk" / "assets" / "specs"   # tracked copies of each spec (live assessment from a clean clone)
SUB_DIR = C.ART_DIR / "submissions"
BUDGET = 24  # per leaderboard (20, then +4 granted sun. 29 nov.)


# ---------------------------------------------------------------- recipes (row-wise, no target)
def _col(name):
    return lambda df: df[name].to_numpy(dtype="float64")


# Frozen target-free constants: lexicon means over train + test (global and per chamber).
NRC_MEAN = {"V": 0.5612, "A": 0.4605}
NRC_SRC_MEAN = {"V": {"assemblee": 0.5517, "senat": 0.5460, "uk_commons": 0.5697, "us_congress": 0.5773},
                "A": {"assemblee": 0.4529, "senat": 0.4528, "uk_commons": 0.4668, "us_congress": 0.4696}}


def _n_hits(df) -> np.ndarray:
    return np.expm1(df["nrc_hit_count_log"].to_numpy(dtype="float64"))


def eb(axis: str, k: float, per_source: bool = False):
    """Shrink the lexicon mean towards a prior, more when few lexicon words are matched:
    (n*m + k*mu) / (n + k). Mechanism: chunk scores carry a neutral prior, short speeches are pulled to it."""
    def f(df):
        m = df[f"nrc_{axis}_mean"].to_numpy(dtype="float64")
        mu = (df["source"].astype(str).map(NRC_SRC_MEAN[axis]).to_numpy(dtype="float64") if per_source
              else NRC_MEAN[axis])
        n = _n_hits(df)
        return (n * m + k * mu) / (n + k)
    return f


def valence_negation(df) -> np.ndarray:
    """Words in a negation scope have their valence flipped around 0.5."""
    share = df["ctx_negation_scope_hit_fraction"].to_numpy(dtype="float64")
    v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(dtype="float64")
    return df["nrc_V_mean"].to_numpy(dtype="float64") - 2 * share * (v_neg - 0.5)


def valence_negint(k: float = 11):
    """eb_mom with two context corrections from family H (information absent from B):
    - words in a negation scope have their valence flipped around 0.5 ("not good" is not positive);
    - words after an intensifier ("very", "deeply") push the speech further from neutral.
    Then the same target-free shrinkage as eb_mom: (n * v' + k * mu) / (n + k)."""
    def f(df):
        share = df["ctx_negation_scope_hit_fraction"].to_numpy(dtype="float64")
        v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(dtype="float64")
        v = df["nrc_V_mean"].to_numpy(dtype="float64") - 2 * share * (v_neg - 0.5)
        n, mu = _n_hits(df), NRC_MEAN["V"]
        shrunk = (n * v + k * mu) / (n + k)
        intens = np.nan_to_num(df["ctx_intensifier_scope_hit_fraction"].to_numpy(dtype="float64"))
        return shrunk + 0.5 * intens * (shrunk - mu)
    return f


def quantile_mid(axis: str):
    """Robust aggregation (closer to a median of chunks than to a mean of words)."""
    return lambda df: ((df[f"nrc_{axis}_q10"] + df[f"nrc_{axis}_q90"]) / 2).to_numpy(dtype="float64")


def _z(x: np.ndarray) -> np.ndarray:
    return (x - np.nanmean(x)) / max(np.nanstd(x), 1e-12)


def arousal_intensity(df) -> np.ndarray:
    """Shrunk lexicon arousal + share of high-arousal words (intense words weigh more in chunk scores)."""
    return _z(eb("A", 30)(df)) + 0.3 * _z(df["ctx_high_arousal_fraction"].to_numpy(dtype="float64"))


def _arousal_composite(df) -> np.ndarray:
    from .arousal_composite import score
    return score(df)


def _arousal_vint(df) -> np.ndarray:
    from .arousal_vint import score
    return score(df)


def _arousal_delex(df) -> np.ndarray:
    from .arousal_delex import score
    return score(df)


def _arousal_hot(df) -> np.ndarray:
    from .arousal_hot import score
    return score(df)


def _arousal_neg(df) -> np.ndarray:
    from .arousal_neg import score
    return score(df)


def _arousal_distil(df) -> np.ndarray:
    from .arousal_distil import score
    return score(df)


def _arousal_notrain(df) -> np.ndarray:
    from .arousal_notrain import score
    return score(df)


def _arousal_distil3(df) -> np.ndarray:
    from .arousal_distil3 import score
    return score(df)


def _arousal_meaning(df) -> np.ndarray:
    from .arousal_distil3 import score_meaning
    return score_meaning(df)


def _arousal_gen2(df) -> np.ndarray:
    from .arousal_distil3 import score_gen2
    return score_gen2(df)


def _arousal_short(df) -> np.ndarray:
    from .arousal_length import score
    return score(df)


def _arousal_s38(df) -> np.ndarray:
    from .arousal_s38 import score
    return score(df)


def _arousal_dom(df) -> np.ndarray:
    from .arousal_dom import score
    return score(df)


def _valence_nrc(df) -> np.ndarray:
    from .valence_nrc import score
    return score(df)


def _valence_distil_text(df, weights: tuple = (0.6, 0.2, 0.2)) -> np.ndarray:
    from .valence_distil_text import score
    return score(df, weights)


def _valence_distil(df, weight: float = 0.5) -> np.ndarray:
    from .valence_distil import score
    return score(df, weight)


def _valence_nrc6(df) -> np.ndarray:
    from .valence_nrc import score6
    return score6(df)


def _valence_nrc5(df) -> np.ndarray:
    from .valence_nrc import score5
    return score5(df)


def _valence_nrc3(df) -> np.ndarray:
    from .valence_nrc import score3
    return score3(df)


def _valence_nrc2(df) -> np.ndarray:
    from .valence_nrc import score2
    return score2(df)


def _valence_mix(df) -> np.ndarray:
    from .valence_mix import score
    return score(df)


def _valence_sentence(df) -> np.ndarray:
    from .valence_sentence import score
    return score(df)


def _arousal_sentence(df) -> np.ndarray:
    from .arousal_sentence import score
    return score(df)


def _lexglove(axis: str, df) -> np.ndarray:
    from .lexglove import score
    return score(df, axis)


RECIPES: dict[str, dict] = {
    "valence": {
        "nrc_raw": _col("nrc_V_mean"),          # lexicon mean on the whole speech (LB 0.27)
        "eb10": eb("V", 10), "eb30": eb("V", 30), "eb100": eb("V", 100),
        # k = word-level variance / true between-speech variance, estimated without target (STATE 28/11 16h30)
        "eb_mom": eb("V", 11),
        "negint": valence_negint(11),
        # negint + sentence cues: questions (-), negation density (-), thanks (+)  (hk/valence_sentence.py)
        "negint_sentence": lambda df: _valence_sentence(df),
        # negint + 0.75 x GloVe "overall meaning" prior, weight motivated by LB-implied correlations (hk/valence_mix.py)
        "negint_glove": lambda df: _valence_mix(df),
        # s07 + French rows pooled with our own NRC v2 measure on the original text (hk/valence_nrc.py)
        "negint_glove_fr": lambda df: _valence_nrc(df),
        # + French Snowball stems + English courtesy filter + VADER (NLTK) as 2nd English instrument
        "negint_glove_fr2": lambda df: _valence_nrc2(df),
        # "swap": s10 without VADER, English measure with the extended register list C+ (hk/valence_nrc.py score3)
        "negint_glove_fr3": lambda df: _valence_nrc3(df),
        # s10 without the GloVe prior: no trained model (mentors' rule, 29 nov.)  (hk/valence_nrc.py score5)
        "fr2_noglove": lambda df: _valence_nrc5(df),
        # compliant + grappillage: shrinkage k = 5, VADER weight 1.0 (hk/valence_nrc.py score6)
        "fr2_noglove_t": lambda df: _valence_nrc6(df),
        # 0.5 x s13 + 0.5 x its GloVe-only distillation (LightGBM trained on TRAIN rows) — rule check pending
        "distil": lambda df: _valence_distil(df),
        # 0.7 x s13 + 0.3 x GloVe distillation (modèle auxiliaire autorisé par le modérateur, sans la cible)
        "distil30": lambda df: _valence_distil(df, 0.3),
        "distil50": lambda df: _valence_distil(df, 0.5),
        # 0.6 base + 0.2 GloVe distillation + 0.2 TEXT distillation (TF-IDF + ridge trained on the train) — hk/valence_distil_text.py
        "distil_glove_text": lambda df: _valence_distil_text(df),
        # strong two-source distillation: 0.3 base + 0.35 GloVe + 0.35 text
        "distil_glove_text_heavy": lambda df: _valence_distil_text(df, (0.3, 0.35, 0.35)),
        "distil_meaning_only": lambda df: _valence_distil_text(df, (0.0, 0.5, 0.5)),
        # PROBE: s26b + 1.0 z_c(log_n_words) (does the valence target depend on length? cf. arousal s35), hk/valence_length.py
        "heavy_len_probe": lambda df: __import__("hk.valence_length", fromlist=["score"]).score(df),
        # FINAL candidate: s26b - 0.35 z_c(log_n_words) (probe s37 = 0.31), hk/valence_length.py
        "heavy_short": lambda df: __import__("hk.valence_length", fromlist=["score"]).score(df, -0.35),
        "eb30_src": eb("V", 30, per_source=True),
        "negation": valence_negation,
        "qmid": quantile_mid("V"),
        # 5 lexicon judges, each shrunk (K=30) towards a GloVe-predicted prior, z-averaged (hk/lexglove.py)
        "lex_glove": lambda df: _lexglove("V", df),
    },
    "arousal": {
        "nrc_raw": _col("nrc_A_mean"),          # LB 0.13
        "eb10": eb("A", 10), "eb30": eb("A", 30), "eb100": eb("A", 100),
        "eb_mom": eb("A", 20),
        "eb30_src": eb("A", 30, per_source=True),
        "intensity": arousal_intensity,
        "qmid": quantile_mid("A"),
        "lex_glove": lambda df: _lexglove("A", df),
        # lexicon arousal + dominance + |valence| + exclamations / "we" / questions (hk/arousal_sentence.py)
        "sentence": lambda df: _arousal_sentence(df),
        # 5 label-free signals (lexicon, GloVe semantics, ! and ?, intensity, -procedural), unit weights
        "composite": lambda df: _arousal_composite(df),
        # composite + shrunk lexicon dominance (within chamber) as 6th signal, hk/arousal_dom.py
        "composite_dom": lambda df: _arousal_dom(df),
        # composite minus 0.25 z(raw lexicon) and 0.25 z(shrunk lexicon): implied corr. analysis, hk/arousal_delex.py
        "composite_delex": lambda df: _arousal_delex(df),
        # composite_delex + 0.3 z(hot emotions anger/fear/surprise, NRC EmoLex, within chamber), hk/arousal_hot.py
        "delex_hot": lambda df: _arousal_hot(df),
        "hot_neg": lambda df: _arousal_neg(df),
        "delex_distil": lambda df: _arousal_distil(df),
        "delex_notrain": lambda df: _arousal_notrain(df),
        "delex_distil3": lambda df: _arousal_distil3(df),
        "distil_meaning": lambda df: _arousal_meaning(df),
        "distil3_gen2": lambda df: _arousal_gen2(df),
        "distil3_short": lambda df: _arousal_short(df),
        "s38": lambda df: _arousal_s38(df),
        # composite_delex + 0.5 z(|best valence - chamber mean|, within chamber), hk/arousal_vint.py
        "delex_vint": lambda df: _arousal_vint(df),
    },
}


def rescale(p: np.ndarray, mean: float | None, std: float | None,
            src_mean: float | None = None, src_std: float | None = None) -> np.ndarray:
    """Affine map to a target mean / std, then clip to the documented target range [0, 1].

    src_mean / src_std are the recipe's statistics frozen on the full test set at `make` time, so that
    the live assessment (10k rows, or a single row) applies exactly the same transformation.
    """
    p = np.asarray(p, dtype="float64")
    fill = src_mean if src_mean is not None else np.nanmean(p)
    p = np.where(np.isnan(p), fill, p)
    if mean is not None and std is not None:
        mu = src_mean if src_mean is not None else p.mean()
        sd = src_std if src_std is not None else p.std()
        p = (p - mu) / max(sd, 1e-12) * std + mean
    return np.clip(p, 0.0, 1.0)


def _scale_arg(s: str | None):
    return (None, None) if not s else tuple(float(x) for x in s.split(","))


def predict_frame(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Apply a submission spec ({target: {recipe, mean, std, [group]}}) to a preprocessed frame.

    Optional "group": {source: {mean, std, src_mean, src_std}} rescales the rows of that source with their own
    frozen mapping (e.g. the Assemblée nationale, which makes up the 10 000 rows of the final evaluation)."""
    out = pd.DataFrame({"id": df["id"].to_numpy()})
    for t, s in spec.items():
        raw = RECIPES[t][s["recipe"]](df)
        pred = rescale(raw, s.get("mean"), s.get("std"), s.get("src_mean"), s.get("src_std"))
        for src, g in (s.get("group") or {}).items():
            m = df["source"].astype(str).to_numpy() == src
            if m.any():
                pred[m] = rescale(raw[m], g["mean"], g["std"], g["src_mean"], g["src_std"])
        out[TARGET_COLS[t]] = pred
    return out


# ---------------------------------------------------------------- commands
def cmd_list(a):
    for t, r in RECIPES.items():
        print(t, ":", ", ".join(r))


def cmd_compare(a):
    df = _load(C.TEST_FILE, None)   # cached preprocessing (key = PREP_VERSION); predict still recomputes from raw
    sc = pd.DataFrame({k: f(df) for k, f in RECIPES[a.target].items()})
    print(sc.describe().T[["mean", "std", "min", "max"]].round(4).to_string())
    print("\nSpearman:\n" + sc.corr(method="spearman").round(3).to_string())


def cmd_make(a):
    vm, vs = _scale_arg(a.v_scale)
    am, as_ = _scale_arg(a.a_scale)
    spec = {"valence": {"recipe": a.valence, "mean": vm, "std": vs},
            "arousal": {"recipe": a.arousal, "mean": am, "std": as_}}
    for t, arg in (("valence", a.v_group), ("arousal", a.a_group)):   # e.g. "assemblee:0.43,0.085;senat:0.50,0.084"
        if arg:
            spec[t]["group"] = {}
            for part in arg.split(";"):
                src, ms = part.split(":"); gm, gs = (float(x) for x in ms.split(","))
                spec[t]["group"][src] = {"mean": gm, "std": gs}
    df = _load(C.TEST_FILE, None)   # cached preprocessing (key = PREP_VERSION); predict still recomputes from raw
    for t, s in spec.items():   # freeze the recipe's own statistics (global and per group) for a batch-independent path
        raw = RECIPES[t][s["recipe"]](df)
        s["src_mean"], s["src_std"] = float(np.nanmean(raw)), float(np.nanstd(raw))
        for src, g in (s.get("group") or {}).items():
            m = df["source"].astype(str).to_numpy() == src
            g["src_mean"], g["src_std"] = float(np.nanmean(raw[m])), float(np.nanstd(raw[m]))
    sub = predict_frame(df, spec)
    tmpl = pd.read_csv(C.DATA_DIR / C.SAMPLE_SUB_FILE, usecols=["id"])
    sub = tmpl.merge(sub, on="id", how="left")
    assert len(sub) == len(tmpl) and not sub.isna().any().any(), "row mismatch or NaN in submission"
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    path = SUB_DIR / f"{a.name}.csv"
    sub.to_csv(path, index=False, float_format="%.3f")
    row = dict(name=a.name, time=f"{datetime.now():%a %H:%M}", spec=json.dumps(spec), notes=a.notes,
               valence_lb=np.nan, arousal_lb=np.nan)
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=list(row))
    log = pd.concat([log[log.name != a.name], pd.DataFrame([row])], ignore_index=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG, index=False)
    # artifacts/ is gitignored: keep a tracked copy of the spec so a clean clone can run `predict`
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    (SPEC_DIR / f"{a.name}.json").write_text(json.dumps(spec, indent=1))
    print(sub.describe().loc[["mean", "std", "min", "max"]].round(4).to_string())
    print(f"==> {path}  ({len(sub)} rows). Upload it to BOTH leaderboards, then:\n"
          f"    python -m hk.unsup record --name {a.name} --valence-lb <score> --arousal-lb <score>")


def cmd_record(a):
    log = pd.read_csv(LOG)
    assert a.name in set(log.name), f"unknown submission {a.name}"
    if a.valence_lb is not None:
        log.loc[log.name == a.name, "valence_lb"] = a.valence_lb
    if a.arousal_lb is not None:
        log.loc[log.name == a.name, "arousal_lb"] = a.arousal_lb
    log.to_csv(LOG, index=False)
    cmd_status(a)


def cmd_status(a):
    if not LOG.exists():
        print("no submission yet")
        return
    log = pd.read_csv(LOG)
    print(log[["name", "time", "valence_lb", "arousal_lb", "notes"]].to_string(index=False))
    print(f"Budget used: valence {log.valence_lb.notna().sum()}/{BUDGET}, arousal {log.arousal_lb.notna().sum()}/{BUDGET}")


def cmd_predict(a):
    """Live assessment path: raw file (text included) -> preprocessing -> recipe -> csv."""
    tracked = SPEC_DIR / f"{a.name}.json"
    if tracked.exists():
        spec = json.loads(tracked.read_text())
    else:
        log = pd.read_csv(LOG)
        spec = json.loads(log.loc[log.name == a.name, "spec"].iloc[0])
    df = _prepared(a.file, a.nrows)
    if "clean_text" not in df:   # preprocessing drops the text; text-based recipes need it back (any input file)
        from .data import _read
        raw = _read(a.file, nrows=a.nrows, usecols=["id", "clean_text"])
        df["clean_text"] = raw.set_index("id")["clean_text"].reindex(df["id"]).to_numpy()
    sub = predict_frame(df, spec)
    sub.to_csv(a.out, index=False, float_format="%.4f")
    print(f"==> {a.out} ({len(sub)} rows)")


def main():
    ap = argparse.ArgumentParser(prog="python -m hk.unsup", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list").set_defaults(fn=cmd_list)
    p = sp.add_parser("compare"); p.add_argument("--target", choices=list(TARGET_COLS), required=True); p.set_defaults(fn=cmd_compare)
    p = sp.add_parser("make")
    p.add_argument("--valence", required=True); p.add_argument("--arousal", required=True)
    p.add_argument("--v-scale"); p.add_argument("--a-scale")
    p.add_argument("--v-group", help="per-source scale, e.g. assemblee:0.43,0.085"); p.add_argument("--a-group")
    p.add_argument("--name", required=True); p.add_argument("--notes", default="")
    p.set_defaults(fn=cmd_make)
    p = sp.add_parser("record"); p.add_argument("--name", required=True)
    p.add_argument("--valence-lb", type=float); p.add_argument("--arousal-lb", type=float); p.set_defaults(fn=cmd_record)
    sp.add_parser("status").set_defaults(fn=cmd_status)
    p = sp.add_parser("predict"); p.add_argument("--name", required=True); p.add_argument("--file", required=True)
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--nrows", type=int, default=None, help="read only the first N rows (assessment: 10000)")
    p.set_defaults(fn=cmd_predict)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
