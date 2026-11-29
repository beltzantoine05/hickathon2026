"""Idea 1: reliability-weighted denoiser. Per language, LightGBM learns nrc_V_mean from all other provided features,
with sample weights = reliability of the lexicon mean (many matched words, low word dispersion, little negation /
mixed polarity). Trained on train, applied to test. Saved predictions for evaluation."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
cols = pd.read_parquet("data/parquet/x_test_final.parquet").columns
feats = [c for c in cols if c not in ("id", "date", "source", "nrc_V_mean") and not c.startswith("Unnamed")]
def reliability(d):
    n = np.expm1(d["nrc_hit_count_log"]); sd = d["nrc_V_std"].clip(lower=0.05)
    noise = sd ** 2 / np.maximum(n, 1)                                   # variance of the speech mean
    ctx = 1 + d["ctx_negation_scope_hit_fraction"].fillna(0) + d["ctx_mixed_valence_local_fraction"].fillna(0)
    return 1 / (noise * ctx + 1e-4)
tr = pd.read_parquet("data/parquet/x_train_final.parquet", columns=["source", "nrc_V_mean"] + feats)
te = pd.read_parquet("data/parquet/x_test_final.parquet", columns=["id", "source", "nrc_V_mean"] + feats)
pred = np.full(len(te), np.nan)
for lang, srcs in (("fr", ["assemblee", "senat"]), ("en", ["uk_commons", "us_congress"])):
    a = tr[tr.source.isin(srcs)].sample(300_000, random_state=0); b = te.source.isin(srcs).to_numpy()
    w = reliability(a); w = w / w.mean()
    m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
    m.fit(a[feats], a["nrc_V_mean"], sample_weight=w)
    pred[b] = m.predict(te.loc[b, feats])
    r = np.corrcoef(pred[b], te.loc[b, "nrc_V_mean"])[0, 1]
    print(f"[{lang}] corr débruité vs nrc_V_mean (test) {r:.3f}")
np.save("data/external/denoiser_test_V.npy", pred)

# version 2: no lexicon-derived inputs at all (nrc_*, ctx_*) -> a genuine "what the rest of the speech suggests" prior
feats2 = [c for c in feats if not c.startswith(("nrc_", "ctx_"))]
pred2 = np.full(len(te), np.nan)
for lang, srcs in (("fr", ["assemblee", "senat"]), ("en", ["uk_commons", "us_congress"])):
    a = tr[tr.source.isin(srcs)].sample(300_000, random_state=0); b = te.source.isin(srcs).to_numpy()
    w = reliability(a); w = w / w.mean()
    m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
    m.fit(a[feats2], a["nrc_V_mean"], sample_weight=w)
    pred2[b] = m.predict(te.loc[b, feats2])
    print(f"[{lang}] sans variables lexique ({len(feats2)} variables) : corr avec nrc_V_mean {np.corrcoef(pred2[b], te.loc[b, 'nrc_V_mean'])[0,1]:.3f}")
np.save("data/external/denoiser2_test_V.npy", pred2)
