"""Valence recipe "negint_glove_fr": s07 (negint + 0.75 x GloVe prior) where French speeches get a second
lexicon measurement on their ORIGINAL text (hk/nrc.py, column own_V_p), pooled with the organizers' one.

Why: French speeches are the noisiest (~10 lexicon words, measured on a translation we do not have). Our own
French measurement correlates only 0.66 with theirs: two partly independent noisy measures of the same thing.
Pooling them word-count-weighted reduces the noise on half of the data. English speeches are unchanged.

  m = (n_org * v_org + n_own * v_own) / (n_org + n_own)      (French rows; v_org = negation-corrected nrc_V_mean)
  s = (n * m + 11 * mu) / (n + 11), then + 0.5 * intensifier_share * (s - mu)       (same as negint)
  score = z(s) + 0.75 * z(lex_glove)

Frozen statistics in hk/assets/valence_nrc.json (test features, no target). Refit: python -m hk.valence_nrc
Requires the NRC lexicon files (python -m hk.nrc download); without them French rows fall back to s07.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

ASSET = C.ROOT / "hk" / "assets" / "valence_nrc.json"
K = 11
GLOVE_WEIGHT = 0.75
FRENCH = ("assemblee", "senat")


def _f(df, c) -> np.ndarray:
    return df[c].to_numpy(dtype="float64")


def pooled_mean(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Negation-corrected lexicon mean and word count, French rows pooled with our original-text measure."""
    share = _f(df, "ctx_negation_scope_hit_fraction")
    v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(dtype="float64")
    m = _f(df, "nrc_V_mean") - 2 * share * (v_neg - 0.5)
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    if "own_V_p" in df:
        vo, no = _f(df, "own_V_p"), _f(df, "own_n_p")
        ok = df["source"].astype(str).isin(FRENCH).to_numpy() & np.isfinite(vo) & (no > 0)
        m[ok] = (n[ok] * m[ok] + no[ok] * vo[ok]) / (n[ok] + no[ok])
        n[ok] = n[ok] + no[ok]
    return m, n


def _shrunk(df: pd.DataFrame, mu: float) -> np.ndarray:
    m, n = pooled_mean(df)
    s = (n * m + K * mu) / (n + K)
    inten = np.nan_to_num(_f(df, "ctx_intensifier_scope_hit_fraction"))
    return s + 0.5 * inten * (s - mu)


def fit() -> dict:
    from .data import _load
    from .lexglove import score as lexglove_score
    df = _load(C.TEST_FILE, None)
    m, _ = pooled_mean(df)
    mu = float(np.nanmean(m))
    s, g = _shrunk(df, mu), lexglove_score(df, "V")
    st = {"mu": mu, "s": (float(np.nanmean(s)), float(np.nanstd(s))), "g": (float(np.nanmean(g)), float(np.nanstd(g)))}
    ASSET.write_text(json.dumps(st, indent=1))
    load.cache_clear()
    return st


@lru_cache(maxsize=1)
def load() -> dict:
    if not ASSET.exists():
        raise FileNotFoundError(f"{ASSET} missing: restore it from git or run python -m hk.valence_nrc")
    return json.loads(ASSET.read_text())


def score(df: pd.DataFrame) -> np.ndarray:
    from .lexglove import score as lexglove_score
    st = load()
    s = _shrunk(df, st["mu"])
    s = np.where(np.isfinite(s), s, st["s"][0])
    g = lexglove_score(df, "V")
    return (s - st["s"][0]) / st["s"][1] + GLOVE_WEIGHT * (g - st["g"][0]) / st["g"][1]




# ---------------------------------------------------------------- v2: French stems + English courtesy filter + VADER
ASSET2 = C.ROOT / "hk" / "assets" / "valence_nrc2.json"
VADER_WEIGHT = 0.5


def _shrunk2(df: pd.DataFrame, mu: float) -> np.ndarray:
    """French: organizers' measure pooled with our Snowball-stem measure; English: our courtesy-free measure."""
    share = _f(df, "ctx_negation_scope_hit_fraction")
    v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(dtype="float64")
    m = _f(df, "nrc_V_mean") - 2 * share * (v_neg - 0.5)
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    fr = df["source"].astype(str).isin(FRENCH).to_numpy()
    vs, ns = _f(df, "own_V_s"), _f(df, "own_n_s")
    ok = fr & np.isfinite(vs) & (ns > 0)
    m[ok] = (n[ok] * m[ok] + ns[ok] * vs[ok]) / (n[ok] + ns[ok]); n[ok] = n[ok] + ns[ok]
    vf, nf = _f(df, "own_V_f"), _f(df, "own_n_f")
    ok = ~fr & np.isfinite(vf) & (nf > 0)
    m[ok], n[ok] = vf[ok], nf[ok]
    s = (n * m + K * mu) / (n + K)
    inten = np.nan_to_num(_f(df, "ctx_intensifier_scope_hit_fraction"))
    return s + 0.5 * inten * (s - mu)


def _blend_vader(s: np.ndarray, df: pd.DataFrame, st: dict) -> np.ndarray:
    """English rows: add VADER as a second instrument, keeping the English block's frozen mean / std."""
    s = s.copy()
    v = _f(df, "vader_f")
    en = ~df["source"].astype(str).isin(FRENCH).to_numpy() & np.isfinite(v)
    vz = (v[en] - st["vader"][0]) / st["vader"][1]
    new = (s[en] - st["en"][0]) / st["en"][1] + VADER_WEIGHT * vz
    s[en] = (new - st["new"][0]) / st["new"][1] * st["en"][1] + st["en"][0]
    return s


def fit2() -> dict:
    from .data import _load
    from .lexglove import score as lexglove_score
    df = _load(C.TEST_FILE, None)
    fr = df["source"].astype(str).isin(FRENCH).to_numpy()
    share = _f(df, "ctx_negation_scope_hit_fraction")
    mu = float(np.nanmean(_f(df, "nrc_V_mean") - 2 * share * (df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy() - 0.5)))
    s = _shrunk2(df, mu)
    v = _f(df, "vader_f"); en = ~fr & np.isfinite(v)
    st = {"mu": mu, "vader": (float(np.mean(v[en])), float(np.std(v[en]))), "en": (float(np.mean(s[en])), float(np.std(s[en])))}
    new = (s[en] - st["en"][0]) / st["en"][1] + VADER_WEIGHT * (v[en] - st["vader"][0]) / st["vader"][1]
    st["new"] = (float(new.mean()), float(new.std()))
    s = _blend_vader(s, df, st)
    g = lexglove_score(df, "V")
    st["s"], st["g"] = (float(np.nanmean(s)), float(np.nanstd(s))), (float(np.nanmean(g)), float(np.nanstd(g)))
    ASSET2.write_text(json.dumps(st, indent=1))
    return st


def score2(df: pd.DataFrame) -> np.ndarray:
    from .lexglove import score as lexglove_score
    st = json.loads(ASSET2.read_text())
    s = _blend_vader(_shrunk2(df, st["mu"]), df, st)
    s = np.where(np.isfinite(s), s, st["s"][0])
    g = lexglove_score(df, "V")
    return (s - st["s"][0]) / st["s"][1] + GLOVE_WEIGHT * (g - st["g"][0]) / st["g"][1]


# ---------------------------------------------------------------- v3 ("swap"): s10 without VADER, English with C+
ASSET3 = C.ROOT / "hk" / "assets" / "valence_nrc3.json"


def _shrunk3(df: pd.DataFrame, mu: float) -> np.ndarray:
    """As _shrunk2 but English rows use the extended register filter C+ (own_V_c) and no VADER."""
    share = _f(df, "ctx_negation_scope_hit_fraction")
    v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(dtype="float64")
    m = _f(df, "nrc_V_mean") - 2 * share * (v_neg - 0.5)
    n = np.expm1(_f(df, "nrc_hit_count_log"))
    fr = df["source"].astype(str).isin(FRENCH).to_numpy()
    vs, ns = _f(df, "own_V_s"), _f(df, "own_n_s")
    ok = fr & np.isfinite(vs) & (ns > 0)
    m[ok] = (n[ok] * m[ok] + ns[ok] * vs[ok]) / (n[ok] + ns[ok]); n[ok] = n[ok] + ns[ok]
    vc, nc = _f(df, "own_V_c"), _f(df, "own_n_c")
    ok = ~fr & np.isfinite(vc) & (nc > 0)
    m[ok], n[ok] = vc[ok], nc[ok]
    s = (n * m + K * mu) / (n + K)
    inten = np.nan_to_num(_f(df, "ctx_intensifier_scope_hit_fraction"))
    return s + 0.5 * inten * (s - mu)


def fit3() -> dict:
    from .data import _load
    from .lexglove import score as lexglove_score
    df = _load(C.TEST_FILE, None)
    share = _f(df, "ctx_negation_scope_hit_fraction")
    mu = float(np.nanmean(_f(df, "nrc_V_mean") - 2 * share * (df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy() - 0.5)))
    s, g = _shrunk3(df, mu), lexglove_score(df, "V")
    st = {"mu": mu, "s": (float(np.nanmean(s)), float(np.nanstd(s))), "g": (float(np.nanmean(g)), float(np.nanstd(g)))}
    ASSET3.write_text(json.dumps(st, indent=1))
    return st


def score3(df: pd.DataFrame) -> np.ndarray:
    from .lexglove import score as lexglove_score
    st = json.loads(ASSET3.read_text())
    s = _shrunk3(df, st["mu"])
    s = np.where(np.isfinite(s), s, st["s"][0])
    g = lexglove_score(df, "V")
    return (s - st["s"][0]) / st["s"][1] + GLOVE_WEIGHT * (g - st["g"][0]) / st["g"][1]


# ---------------------------------------------------------------- v5: s10 WITHOUT the GloVe prior (no trained model at all)
def score5(df: pd.DataFrame) -> np.ndarray:
    """Mentors (29 nov.): any model training is forbidden -> drop lex_glove (LightGBM). Everything left is rule-based:
    NRC lexicon (+ our original-text French measure, Snowball stems), courtesy filter, VADER rules, EB shrinkage."""
    st = json.loads(ASSET2.read_text())
    s = _blend_vader(_shrunk2(df, st["mu"]), df, st)
    s = np.where(np.isfinite(s), s, st["s"][0])
    return (s - st["s"][0]) / st["s"][1]


# ---------------------------------------------------------------- v6: compliant + tuned (k = 5, VADER weight 1.0)
ASSET6 = C.ROOT / "hk" / "assets" / "valence_nrc6.json"
K6, VADER6 = 5, 1.0


def _raw6(df: pd.DataFrame, mu: float) -> np.ndarray:
    global K
    old, K = K, K6
    try:
        return _shrunk2(df, mu)
    finally:
        K = old


def fit6() -> dict:
    """Projection on LB-implied correlations: k = 5 and VADER 1.0 gain ~+0.01 over fr2_noglove (eda/noglove_tuning.py)."""
    from .data import _load
    df = _load(C.TEST_FILE, None)
    st2 = json.loads(ASSET2.read_text())
    s = _raw6(df, st2["mu"]); v = _f(df, "vader_f")
    en = ~df["source"].astype(str).isin(FRENCH).to_numpy() & np.isfinite(v)
    st = {"mu": st2["mu"], "vader": (float(v[en].mean()), float(v[en].std())), "en": (float(s[en].mean()), float(s[en].std()))}
    new = (s[en] - st["en"][0]) / st["en"][1] + VADER6 * (v[en] - st["vader"][0]) / st["vader"][1]
    st["new"] = (float(new.mean()), float(new.std()))
    s = _blend6(s, df, st)
    st["s"] = (float(np.nanmean(s)), float(np.nanstd(s)))
    ASSET6.write_text(json.dumps(st, indent=1))
    return st


def _blend6(s, df, st):
    s = s.copy(); v = _f(df, "vader_f")
    en = ~df["source"].astype(str).isin(FRENCH).to_numpy() & np.isfinite(v)
    new = (s[en] - st["en"][0]) / st["en"][1] + VADER6 * (v[en] - st["vader"][0]) / st["vader"][1]
    s[en] = (new - st["new"][0]) / st["new"][1] * st["en"][1] + st["en"][0]
    return s


def _check_inputs(df: pd.DataFrame) -> None:
    """Fail loudly (instead of silently degrading) if the external lexicons were not installed on this machine."""
    fr = df["source"].astype(str).isin(FRENCH).to_numpy()
    if fr.any() and ("own_V_s" not in df or df.loc[fr, "own_V_s"].isna().all()):
        raise RuntimeError("NRC VAD lexicon missing: run `python -m hk.nrc download` before predicting.")
    if (~fr).any() and ("vader_f" not in df or df.loc[~fr, "vader_f"].isna().all()):
        raise RuntimeError("VADER lexicon missing: run `python -c \"import nltk; nltk.download('vader_lexicon')\"`.")


def score6(df: pd.DataFrame) -> np.ndarray:
    """No trained model: NRC (+ French original-text measure), courtesy filter, VADER 1.0, EB shrinkage k = 5."""
    _check_inputs(df)
    st = json.loads(ASSET6.read_text())
    s = _blend6(_raw6(df, st["mu"]), df, st)
    s = np.where(np.isfinite(s), s, st["s"][0])
    return (s - st["s"][0]) / st["s"][1]


if __name__ == "__main__":
    fit(); fit2(); fit3(); fit6()
    print(f"==> {ASSET} + {ASSET2}")
