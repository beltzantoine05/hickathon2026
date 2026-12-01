"""Label-free scoring and prediction: there is no y_train, the leaderboards (Lin's CCC) were the only feedback.

A *recipe* is a named function ``df -> score`` built from the provided features (no target). A *spec* freezes one
recipe per target plus an affine calibration (global and per parliament), so that any file -- the full test set,
10,000 rows or a single row -- gets exactly the same transformation. Specs live in ``hk/assets/specs/``.

Final submissions:
  valence  s38_valence_short        (leaderboard CCC 0.64)
  arousal  s38_arousal_gamble_live  (leaderboard CCC 0.60)

Commands:
  python -m hk.unsup list
  python -m hk.unsup predict --name s38_valence_short --file x_test.csv [--nrows 10000] --out preds.csv
  python -m hk.unsup make --name <spec> --target valence --recipe heavy_short --scale 0.47,0.075 \
      --group "assemblee:0.4889,0.0864;senat:0.4982,0.0837;uk_commons:0.4724,0.0694;us_congress:0.4764,0.0697"
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from .data import _load, _prepared, _read

TARGET_COLS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
SPEC_DIR = C.ROOT / "hk" / "assets" / "specs"
SUB_DIR = C.ART_DIR / "submissions"


# ---------------------------------------------------------------- recipes (row-wise, no target)
def _valence_short(df: pd.DataFrame) -> np.ndarray:
    """Base score + GloVe and text distillations, then the speech-length term (hk/valence_length.py)."""
    from .valence_length import LAM_FINAL, score
    return score(df, LAM_FINAL)


def _arousal_distil3(df: pd.DataFrame) -> np.ndarray:
    """Base composite + GloVe and text distillations, 1/3 each (hk/arousal_distil3.py)."""
    from .arousal_distil3 import score
    return score(df)


def _arousal_short(df: pd.DataFrame) -> np.ndarray:
    """distil3 + the speech-length term (hk/arousal_length.py)."""
    from .arousal_length import score
    return score(df)


def _arousal_s38(df: pd.DataFrame) -> np.ndarray:
    """distil3_short + sitting heat + very short speeches (hk/arousal_s38.py)."""
    from .arousal_s38 import score
    return score(df)


RECIPES: dict[str, dict] = {
    "valence": {"heavy_short": _valence_short},
    "arousal": {"delex_distil3": _arousal_distil3, "distil3_short": _arousal_short, "s38": _arousal_s38},
}


# ---------------------------------------------------------------- calibration
def rescale(p: np.ndarray, mean: float | None, std: float | None,
            src_mean: float | None = None, src_std: float | None = None) -> np.ndarray:
    """Affine map to a target mean / std, then clip to the target range [0, 1].

    src_mean / src_std are the recipe's statistics frozen on the full test set when the spec was made, so a
    10,000-row file (or a single row) gets exactly the same transformation as the submission.
    """
    p = np.asarray(p, dtype="float64")
    fill = src_mean if src_mean is not None else np.nanmean(p)
    p = np.where(np.isnan(p), fill, p)
    if mean is not None and std is not None:
        mu = src_mean if src_mean is not None else p.mean()
        sd = src_std if src_std is not None else p.std()
        p = (p - mu) / max(sd, 1e-12) * std + mean
    return np.clip(p, 0.0, 1.0)


def predict_frame(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Apply a spec ({target: {recipe, mean, std, src_mean, src_std, [group]}}) to a preprocessed frame.

    Optional "group": {source: {mean, std, src_mean, src_std}} gives each parliament its own frozen mapping
    (target means per parliament estimated with leaderboard probes)."""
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


def load_spec(name: str) -> dict:
    return json.loads((SPEC_DIR / f"{name}.json").read_text())


# ---------------------------------------------------------------- commands
def cmd_list(a):
    for t, r in RECIPES.items():
        print(t, ":", ", ".join(r))
    print("specs :", ", ".join(sorted(p.stem for p in SPEC_DIR.glob("*.json"))))


def cmd_predict(a):
    """Inference path: raw file (text included) -> preprocessing -> recipe -> calibration -> csv."""
    spec = load_spec(a.name)
    df = _prepared(a.file, a.nrows)
    if "clean_text" not in df:   # preprocessing drops the text; the text distillation needs it back
        raw = _read(a.file, nrows=a.nrows, usecols=["id", "clean_text"])
        df = df.assign(clean_text=raw.set_index("id")["clean_text"].reindex(df["id"]).to_numpy())
    sub = predict_frame(df, spec)
    sub.to_csv(a.out, index=False, float_format="%.4f")
    print(f"==> {a.out} ({len(sub)} rows)")


def cmd_make(a):
    """Freeze a recipe + calibration into a spec, computed on the full test set (features only, no target)."""
    mean, std = (float(x) for x in a.scale.split(","))
    spec = {a.target: {"recipe": a.recipe, "mean": mean, "std": std}}
    if a.group:   # e.g. "assemblee:0.4889,0.0864;senat:0.4982,0.0837"
        spec[a.target]["group"] = {}
        for part in a.group.split(";"):
            src, ms = part.split(":")
            gm, gs = (float(x) for x in ms.split(","))
            spec[a.target]["group"][src] = {"mean": gm, "std": gs}
    df = _load(C.TEST_FILE, None)
    s = spec[a.target]
    raw = RECIPES[a.target][a.recipe](df)
    s["src_mean"], s["src_std"] = float(np.nanmean(raw)), float(np.nanstd(raw))
    for src, g in (s.get("group") or {}).items():
        m = df["source"].astype(str).to_numpy() == src
        g["src_mean"], g["src_std"] = float(np.nanmean(raw[m])), float(np.nanstd(raw[m]))
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    (SPEC_DIR / f"{a.name}.json").write_text(json.dumps(spec, indent=1))
    sub = predict_frame(df, spec)
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    sub.to_csv(SUB_DIR / f"{a.name}.csv", index=False, float_format="%.3f")
    print(f"==> spec {SPEC_DIR / (a.name + '.json')}, submission {SUB_DIR / (a.name + '.csv')} ({len(sub)} rows)")


def main():
    ap = argparse.ArgumentParser(prog="python -m hk.unsup", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list").set_defaults(fn=cmd_list)
    p = sp.add_parser("predict")
    p.add_argument("--name", required=True, help="spec name, e.g. s38_valence_short")
    p.add_argument("--file", required=True)
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--nrows", type=int, default=None, help="read only the first N rows")
    p.set_defaults(fn=cmd_predict)
    p = sp.add_parser("make")
    p.add_argument("--name", required=True); p.add_argument("--target", choices=list(TARGET_COLS), required=True)
    p.add_argument("--recipe", required=True); p.add_argument("--scale", required=True, help="global mean,std")
    p.add_argument("--group", help="per-parliament mean,std, e.g. assemblee:0.4889,0.0864;senat:0.4982,0.0837")
    p.set_defaults(fn=cmd_make)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
