"""Re-examine every abandoned valence idea ON TOP OF the final s26b, with the change-size comparator.

Each variant changes ONE thing in s26b (= 0.3 base + 0.35 GloVe distillation + 0.35 text distillation, calibrated per
parliament). It is recalibrated exactly like a submission (per-parliament standardization -> s26b target mean/std),
then compared to s26b: d = sqrt(2 (1 - r)), possible LB move = d x [-0.13 ; +0.19] (efficiencies measured on our 11
submission pairs, eda/comparator_pairs.py). d < 0.07 => |move| < 0.013: below the LB rounding, truly invisible.
Base-level variants keep the two distillations frozen (they were taught by the s13 base).
Run: PYTHONPATH=. .venv/bin/python eda/rechallenge_abandoned.py
"""
import json

import numpy as np
import pandas as pd

from hk import config as C
from hk import valence_nrc as V
from hk.data import _load
from hk.preprocess import GLOVE
from hk import valence_distil as D, valence_distil_text as T

EFF = (-0.132, 0.190)
SPEC = json.loads((C.ROOT / "hk/assets/specs/s26b_distil_heavy.json").read_text())["valence"]


def calibrate(raw, src):
    out = np.empty_like(raw)
    for s, g in SPEC["group"].items():
        m = src == s
        out[m] = (raw[m] - raw[m].mean()) / raw[m].std() * g["std"] + g["mean"]
    return np.clip(out, 0, 1)


def base_variant(df, k=5, vader=1.0, inten=0.5, negation=True, en_col="own_V_f", fr_own=True, fr_org=True):
    """score6 with one knob changed (same steps as hk.valence_nrc._shrunk2 / _blend6)."""
    st = json.loads(V.ASSET6.read_text()); mu = st["mu"]
    f = lambda c: df[c].to_numpy(dtype="float64")
    share = f("ctx_negation_scope_hit_fraction") if negation else 0.0
    v_neg = df["ctx_negation_scope_valence_mean"].fillna(0.5).to_numpy(dtype="float64")
    m = f("nrc_V_mean") - 2 * share * (v_neg - 0.5)
    n = np.expm1(f("nrc_hit_count_log"))
    fr = df["source"].astype(str).isin(V.FRENCH).to_numpy()
    vs, ns = f("own_V_s"), f("own_n_s")
    ok = fr & np.isfinite(vs) & (ns > 0)
    if fr_own and fr_org:
        m[ok] = (n[ok] * m[ok] + ns[ok] * vs[ok]) / (n[ok] + ns[ok]); n[ok] = n[ok] + ns[ok]
    elif fr_own:
        m[ok], n[ok] = vs[ok], ns[ok]
    if en_col:
        vf, nf = f(en_col), f(en_col.replace("_V_", "_n_"))
        ok = ~fr & np.isfinite(vf) & (nf > 0)
        m[ok], n[ok] = vf[ok], nf[ok]
    s = (n * m + k * mu) / (n + k)
    s = s + inten * np.nan_to_num(f("ctx_intensifier_scope_hit_fraction")) * (s - mu)
    v = f("vader_f"); en = ~fr & np.isfinite(v)
    e = (s[en] - s[en].mean()) / s[en].std() + vader * (v[en] - v[en].mean()) / v[en].std()
    s[en] = (e - e.mean()) / e.std() * s[en].std() + s[en].mean()
    s = np.where(np.isfinite(s), s, np.nanmean(s))
    return (s - s.mean()) / s.std()


def main():
    df = _load(C.TEST_FILE, None)
    src = df["source"].astype(str).to_numpy()
    dg = D.load()
    zb = (V.score6(df) - dg["z_base"][0]) / dg["z_base"][1]
    zg = (dg["model"].predict(df[GLOVE].to_numpy(dtype="float64")) - dg["z_distil"][0]) / dg["z_distil"][1]
    zt = T.text_distil(df)
    ref = calibrate(0.3 * zb + 0.35 * zg + 0.35 * zt, src)
    off = pd.read_csv(C.ART_DIR / "submissions/s26b_distil_heavy.csv").set_index("id").reindex(df["id"]).iloc[:, 0].to_numpy()
    print(f"contrôle : r(reconstruction, fichier s26b) = {np.corrcoef(ref, off)[0, 1]:.4f}  ({len(df):,} lignes)")
    b = lambda **kw: 0.3 * base_variant(df, **kw) + 0.35 * zg + 0.35 * zt
    from hk.lexglove import score as lexglove_score
    lg = lexglove_score(df, "V"); lg = (lg - np.nanmean(lg)) / np.nanstd(lg)
    sit = pd.Series(0.3 * zb + 0.35 * zg + 0.35 * zt)
    key = pd.Series(src) + "|" + pd.read_parquet(C.DATA_DIR / "parquet/x_test_final.parquet", columns=["id", "date"]).set_index("id")["date"].reindex(df["id"]).astype(str).to_numpy()
    sit_mean = sit.groupby(key.to_numpy()).transform("mean").to_numpy()
    VAR = {  # name: (raw score, history of the idea)
        "VADER anglais ×0 (retiré)": (b(vader=0.0), "dose « illisible » (s10)"),
        "VADER anglais ×2": (b(vader=2.0), "dose « illisible » (s10)"),
        "k = 3": (b(k=3), "recalibrage « +0,01 seulement »"),
        "k = 11": (b(k=11), "ancien k (s09/s10)"),
        "intensifieurs retirés": (b(inten=0.0), "jamais isolé"),
        "négation retirée (témoin)": (b(negation=False), "mesuré +0,04 (s04→s05)"),
        "politesse C+ (s11)": (b(en_col="own_V_c"), "mesuré −0,02 (s10→s11, sans VADER)"),
        "anglais sans filtre politesse": (b(en_col=None), "jamais soumis seul"),
        "FR : notre mesure seule": (b(fr_org=False), "jamais soumis"),
        "FR : mesure organisateurs seule": (b(fr_own=False), "retrait de s09 (+0,04)"),
        "+ lex_glove dans la base (0,75)": (0.3 * (zb + 0.75 * lg) / np.std(zb + 0.75 * lg) + 0.35 * zg + 0.35 * zt, "retiré s13 (règle levée ensuite)"),
        "poids base 0 (GloVe 0,5 + texte 0,5)": (0.5 * zg + 0.5 * zt, "arousal s31 = s30"),
        "poids 1/3 chacun": ((zb + zg + zt) / 3, "arousal s30"),
        "texte lourd (0,2/0,3/0,5)": (0.2 * zb + 0.3 * zg + 0.5 * zt, "nouveau"),
        "séance : +0,3 × moyenne de la séance": ((sit + 0.3 * sit_mean).to_numpy(), "nouveau (Axelle) ⚠ dépend du lot"),
    }
    rows = []
    for name, (raw, hist) in VAR.items():
        p = calibrate(np.asarray(raw, dtype="float64"), src)
        r = np.corrcoef(p, ref)[0, 1]; d = np.sqrt(2 * (1 - r))
        rows.append({"variante": name, "historique": hist, "spearman": pd.Series(p).corr(pd.Series(ref), method="spearman"),
                     "d": d, "LB_min": d * EFF[0], "LB_max": d * EFF[1]})
    t = pd.DataFrame(rows).sort_values("d", ascending=False)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    t.to_csv(C.ART_DIR / "reports/rechallenge_abandoned.csv", index=False)


if __name__ == "__main__":
    main()
