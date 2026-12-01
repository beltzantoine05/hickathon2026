"""Arousal recipe "s38": s36 + debate heat of the sitting + a bonus for very short speeches (LB 0.60).

Built by experiments/arousal_gamble.py (last upload). In prediction units, per speech:
  p38 = p36 + 0.3 * g_sit + 0.2 * u_perp
  p36    = s36 prediction (spec s36_arousal_short)            p30 = s30 prediction (spec s30_arousal_distil3)
  g_sit  = mean of p30 over the speech's sitting (source x date) - chamber mean of p30      (sitting probe s33)
  u      = sd_c(p36) * z_c(1[exp(log_n_words) <= 5.5])        very short speeches (<= ~4 words)
  u_perp = u minus its projection on (p30 - mean, g_len, g_sit), rescaled to sd(u)   (only what s36 lacks)
  g_len  = sd_c(p30) * z_c(log_n_words)
Every statistic (chamber means / sds, sitting means, projection coefficients) is frozen on the test features in
hk/assets/arousal_s38.json, so a 10k extract gets exactly the submitted values; an unknown sitting gets g_sit = 0.
No target used. Refit with ``python -m hk.arousal_s38`` (needs the s30 / s36 specs).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

ASSET = C.ROOT / "hk" / "assets" / "arousal_s38.json"
W_SIT, W_SHORT, NW_MAX = 0.3, 0.2, 5.5


def _preds(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """s30 and s36 arousal predictions (frozen specs)."""
    from .unsup import SPEC_DIR, predict_frame
    out = []
    for name in ("s30_arousal_distil3", "s36_arousal_short"):
        spec = json.loads((SPEC_DIR / f"{name}.json").read_text())
        out.append(predict_frame(df, {"arousal": spec["arousal"]})["arousal_chunks_weighted_mean"].to_numpy(dtype="float64"))
    return out[0], out[1]


def _parts(df: pd.DataFrame, st: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p30, p36 = _preds(df)
    src = df["source"].astype(str)
    m = lambda d: src.map({k: v[0] for k, v in d.items()}).to_numpy(dtype="float64")
    s = lambda d: src.map({k: v[1] for k, v in d.items()}).to_numpy(dtype="float64")
    L = df["log_n_words"].to_numpy(dtype="float64")
    key = (src + "|" + df["date"].astype(str))
    g_sit = key.map(st["sit"]).fillna(0.0).to_numpy(dtype="float64")
    g_len = s(st["p30"]) * (L - m(st["L"])) / s(st["L"])
    u = s(st["p36"]) * ((np.exp(L) <= NW_MAX).astype("float64") - m(st["ind"])) / s(st["ind"])
    G = np.vstack([p30 - st["p30_mean"], g_len, g_sit])
    u_perp = (u - np.asarray(st["beta"]) @ G) * st["perp_scale"]
    return p36, g_sit, u_perp


def fit() -> dict:
    """Freeze all statistics on the test features (no target), exactly as experiments/arousal_gamble.py computed them."""
    from .data import _prepared
    df = _prepared(C.TEST_FILE)
    p30, p36 = _preds(df)
    src = df["source"].astype(str).to_numpy()
    L = df["log_n_words"].to_numpy(dtype="float64")
    ind = (np.exp(L) <= NW_MAX).astype("float64")
    t = pd.DataFrame({"p30": p30, "p36": p36, "L": L, "ind": ind, "src": src})
    st: dict = {k: {c: (float(g.mean()), float(g.std())) for c, g in t.groupby("src")[k]} for k in ("p30", "p36", "L", "ind")}
    st["p30_mean"] = float(p30.mean())
    key = pd.Series(src) + "|" + df["date"].astype(str).reset_index(drop=True)
    chamber_mean = t.groupby("src")["p30"].transform("mean")
    g_sit = pd.Series(p30).groupby(key).transform("mean") - chamber_mean
    st["sit"] = {k: float(v) for k, v in pd.Series(g_sit.to_numpy(), index=key).groupby(level=0).first().items()}
    st["beta"], st["perp_scale"] = [0.0, 0.0, 0.0], 1.0
    load.cache_clear()
    _, gs, _ = _parts_raw(df, st, p30, p36)
    G = np.vstack([p30 - st["p30_mean"], gs[0], gs[1]])
    u = gs[2]
    beta = np.linalg.lstsq(G.T, u, rcond=None)[0]
    perp = u - beta @ G
    st["beta"], st["perp_scale"] = [float(b) for b in beta], float(u.std() / perp.std())
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    ASSET.write_text(json.dumps(st))
    load.cache_clear()
    return st


def _parts_raw(df, st, p30, p36):
    """g_len, g_sit and the raw indicator term u (helper for fit)."""
    src = df["source"].astype(str)
    m = lambda d: src.map({k: v[0] for k, v in d.items()}).to_numpy(dtype="float64")
    s = lambda d: src.map({k: v[1] for k, v in d.items()}).to_numpy(dtype="float64")
    L = df["log_n_words"].to_numpy(dtype="float64")
    key = (src + "|" + df["date"].astype(str))
    g_sit = key.map(st["sit"]).fillna(0.0).to_numpy(dtype="float64")
    g_len = s(st["p30"]) * (L - m(st["L"])) / s(st["L"])
    u = s(st["p36"]) * ((np.exp(L) <= NW_MAX).astype("float64") - m(st["ind"])) / s(st["ind"])
    return None, (g_len, g_sit, u), None


@lru_cache(maxsize=1)
def load() -> dict:
    """Frozen statistics (git-tracked asset)."""
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.arousal_s38")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    """s38 arousal prediction in target units (the spec maps it 1:1)."""
    p36, g_sit, u_perp = _parts(df, load())
    return p36 + W_SIT * g_sit + W_SHORT * u_perp


if __name__ == "__main__":
    fit()
    print(f"==> {ASSET}")
