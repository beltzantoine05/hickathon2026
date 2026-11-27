"""Command-line entry point:  python -m hk.run <command> [options]

  status                         experiments leaderboard + submission budget (cheap, use often)
  profile   [--nrows N]          data profile -> artifacts/reports/profile.md
  cv        --model lgbm|xgb|cat|linear [--fs base] [--params tuned|'{json}'] [--nrows N] [--notes ..]
  tune      --model lgbm [--trials 40] [--frac 0.2] [--timeout S]
  blend     --exps ID ID ... [--method hill|stack]
  submit    --exp ID             build the csv (does NOT upload)
  record    --exp ID --lb SCORE  log an uploaded submission and its leaderboard score
  explain   [--fs base]          SHAP top features -> artifacts/reports/shap_top.{csv,png}
  fit-full  --model lgbm [--fs base] [--params tuned] [--iters N]   final model -> artifacts/models/
  predict   --model-file F [--nrows N] [--out F]                    inference only (used live)
  assess    [--model-file F] [--nrows 10000]                        code-assessment dry run
  image-profile [--nrows N]      images: counts, sizes, contact sheet -> artifacts/reports/
  embed     [--backbone NAME] [--nrows N]   images -> frozen-backbone embeddings (+PCA) as features
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data import features_only, load_test, load_train, split_xy, test_ids
from .features import align_categories, apply_dtypes, build


def encode_target(y: pd.Series) -> np.ndarray:
    """Classification targets -> 0..K-1 (classes saved for decoding at submission time)."""
    if C.TASK == "regression":
        return y.to_numpy(dtype=float)
    cls = sorted(y.dropna().unique().tolist())
    C.ART_DIR.mkdir(parents=True, exist_ok=True)
    (C.ART_DIR / "classes.json").write_text(json.dumps([c if isinstance(c, (int, float, str)) else str(c) for c in cls]))
    return y.map({c: i for i, c in enumerate(cls)}).to_numpy(dtype=int)


def prepare(nrows: int | None = None, fs: str = "base"):
    """Load, build features and align categories. Returns X, y, X_test, dtypes, groups."""
    tr, te = load_train(nrows), load_test(nrows)
    tr = tr[tr[C.TARGET].notna()].reset_index(drop=True)
    X, y = split_xy(tr)
    X, Xt = build(X, fs), build(features_only(te), fs)
    Xt = Xt.reindex(columns=X.columns)
    X, Xt, dtypes = align_categories(X, Xt)
    groups = tr[C.GROUP_COL].to_numpy() if C.GROUP_COL else None
    return X, encode_target(y), Xt, dtypes, groups


def load_params(model: str, spec: str | None) -> dict | None:
    if not spec:
        return None
    if spec == "tuned":
        return json.loads((C.ART_DIR / "params" / f"{model}.json").read_text())
    return json.loads(spec)


def cmd_status(a):
    from .cv import read_experiments
    ex = read_experiments()
    if len(ex):
        from .metrics import greater_is_better
        ex = ex.sort_values("cv", ascending=not greater_is_better())
        print(f"Top experiments ({len(ex)} total, metric {C.METRIC}):")
        print(ex[["exp_id", "model", "features", "cv", "cv_std", "best_iter", "seconds", "notes"]]
              .head(a.top).to_string(index=False))
    else:
        print("No experiment yet.")
    from .submit import SUB_LOG
    if SUB_LOG.exists():
        s = pd.read_csv(SUB_LOG)
        up = s[s.uploaded.astype(str).eq("True")]
        print(f"\nLeaderboard budget: {len(up)}/{C.MAX_SUBMISSIONS} used")
        if len(up):
            print(up[["exp_id", "cv", "lb"]].to_string(index=False))


def cmd_profile(a):
    from .profile import profile
    print(profile(a.nrows))


def cmd_cv(a):
    from .cv import run_cv
    X, y, Xt, _, groups = prepare(a.nrows, a.fs)
    run_cv(a.model, X, y, Xt, load_params(a.model, a.params), a.fs, a.notes, groups, a.tag)


def cmd_tune(a):
    from .tune import tune
    X, y, _, _, _ = prepare(a.nrows, a.fs)
    tune(a.model, X, y, a.trials, a.frac, a.timeout)


def cmd_blend(a):
    from .ensemble import blend
    tr = load_train(a.nrows)
    blend(a.exps, encode_target(tr.loc[tr[C.TARGET].notna(), C.TARGET]), a.method)


def cmd_submit(a):
    from .submit import make
    make(a.exp)


def cmd_record(a):
    from .submit import record
    record(a.exp, a.lb)


def cmd_explain(a):
    from .explain import explain
    X, y, _, _, _ = prepare(a.nrows, a.fs)
    print(explain(X, y).round(4).to_string())


def cmd_fit_full(a):
    from .cv import read_experiments
    from .models import Model, iterations_param
    X, y, _, dtypes, _ = prepare(a.nrows, a.fs)
    iters = a.iters
    if iters is None:
        ex = read_experiments()
        ex = ex[(ex.model == a.model) & (ex.features == a.fs)] if len(ex) else ex
        iters = int(ex.best_iter.dropna().iloc[-1] * 1.1) if len(ex) and ex.best_iter.notna().any() else 1000
    params = {**(load_params(a.model, a.params) or {})}
    if a.model != "linear":
        params[iterations_param(a.model)] = iters
    t0 = time.time()
    m = Model(a.model, params=params).fit(X, y)
    out = C.ART_DIR / "models"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.model}_{a.fs}.joblib"
    joblib.dump(dict(model=m, dtypes=dtypes, fs=a.fs, columns=list(X.columns)), path)
    print(f"==> {path}  ({iters} iterations, {time.time() - t0:.0f}s)")


def predict_file(model_file: str, nrows: int | None = None, live_images: bool = False) -> pd.DataFrame:
    """Inference path: raw test file (and raw images if live_images) -> features -> predictions."""
    from .submit import build_frame
    bundle = joblib.load(model_file)
    te = load_test(nrows, live_images=live_images)
    Xt = build(features_only(te), bundle["fs"]).reindex(columns=bundle["columns"])
    Xt = apply_dtypes(Xt, bundle["dtypes"])
    return build_frame(test_ids(te), bundle["model"].predict(Xt))


def cmd_predict(a):
    sub = predict_file(a.model_file, a.nrows)
    sub.to_csv(a.out, index=False)
    print(f"==> {a.out} ({len(sub)} rows)")


def cmd_assess(a):
    """Mimics the live code assessment: preprocessing + inference on N rows, timed and checked."""
    t0 = time.time()
    model_file = a.model_file
    if model_file is None:
        print("No --model-file: training a quick lgbm on the subsample first.")
        ns = argparse.Namespace(model="lgbm", fs="base", params=None, iters=200, nrows=a.nrows)
        cmd_fit_full(ns)
        model_file = str(C.ART_DIR / "models" / "lgbm_base.joblib")
    sub = predict_file(model_file, a.nrows, live_images=bool(C.IMAGE_FEATURES))
    assert len(sub) > 0 and not sub.isna().any().any(), "empty output or NaN predictions"
    print(sub.head().to_string(index=False))
    print(f"==> ASSESSMENT DRY RUN OK: {len(sub)} rows in {time.time() - t0:.1f}s")


def cmd_embed(a):
    from .data import _load
    from .images import build_embeddings
    name = build_embeddings(_load(C.TRAIN_FILE, a.nrows), _load(C.TEST_FILE, a.nrows),
                            backbone=a.backbone, batch_size=a.batch_size)
    print(f"Next: IMAGE_FEATURES = [\"{name}\"] in hk/config.py, then cv as usual.")


def cmd_image_profile(a):
    from .data import _load, _read
    from .images import image_profile
    tr = _load(C.TRAIN_FILE, a.nrows)
    y = None
    if C.TARGET in tr.columns:
        y = tr[C.TARGET]
    elif C.TARGET_FILE:
        y = _read(C.TARGET_FILE, a.nrows).iloc[:, -1]
    text = image_profile(tr, y)
    out = C.ART_DIR / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "images_profile.md").write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *args):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--nrows", type=int, default=None)
        for kind in args:
            if kind == "model":
                s.add_argument("--model", default="lgbm", choices=["lgbm", "xgb", "cat", "linear"])
            if kind == "fs":
                s.add_argument("--fs", default="base")
            if kind == "params":
                s.add_argument("--params", default=None)
        return s

    add("status", cmd_status).add_argument("--top", type=int, default=15)
    add("profile", cmd_profile)
    s = add("cv", cmd_cv, "model", "fs", "params")
    s.add_argument("--notes", default="")
    s.add_argument("--tag", default=None)
    s = add("tune", cmd_tune, "model", "fs")
    s.add_argument("--trials", type=int, default=40)
    s.add_argument("--frac", type=float, default=0.2)
    s.add_argument("--timeout", type=int, default=None)
    s = add("blend", cmd_blend)
    s.add_argument("--exps", nargs="+", required=True)
    s.add_argument("--method", default="hill", choices=["hill", "stack"])
    add("submit", cmd_submit).add_argument("--exp", required=True)
    s = add("record", cmd_record)
    s.add_argument("--exp", required=True)
    s.add_argument("--lb", type=float, required=True)
    add("explain", cmd_explain, "fs")
    add("fit-full", cmd_fit_full, "model", "fs", "params").add_argument("--iters", type=int, default=None)
    s = add("predict", cmd_predict)
    s.add_argument("--model-file", required=True)
    s.add_argument("--out", default=str(C.ART_DIR / "predictions.csv"))
    s = add("assess", cmd_assess)
    s.add_argument("--model-file", default=None)
    s.set_defaults(nrows=10000)

    add("image-profile", cmd_image_profile)
    s = add("embed", cmd_embed)
    s.add_argument("--backbone", default=None)
    s.add_argument("--batch-size", type=int, default=64)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
