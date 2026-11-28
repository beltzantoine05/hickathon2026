"""GloVe(50) -> non-lexicon part of the composite (OOF ridge + lgbm), novelty vs delex. No target.
Run: .venv/bin/python eda/arousal_glove_nonlex.py"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict, KFold
import lightgbm as lgb
ROOT = Path(__file__).resolve().parents[1]
Bd = pd.read_parquet(ROOT / "artifacts/cache/arousal_basis.parquet")
G = pd.read_parquet(ROOT / "data/parquet/x_test_final.parquet", columns=[f"glove_mean_{i:02d}" for i in range(50)] + ["nrc_hit_count_log", "source"])
Z = (Bd - Bd.mean()) / Bd.std()
nonlex = (5 * Z["comp"] - Z["eb"] - Z["lexg"]).to_numpy()
rng = np.random.default_rng(0); idx = rng.choice(len(G), 120000, replace=False)
X = G[[f"glove_mean_{i:02d}" for i in range(50)]].to_numpy()[idx]; X = np.nan_to_num(X)
kf = KFold(5, shuffle=True, random_state=0)
for name, y in {"nonlex": nonlex[idx], "delex": Z["delex"].to_numpy()[idx]}.items():
    pr = cross_val_predict(Ridge(1.0), X, y, cv=kf)
    pl = cross_val_predict(lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, verbose=-1), X, y, cv=kf)
    for k, p in {"ridge": pr, "lgbm": pl}.items():
        c = lambda a: np.corrcoef(p, a[idx])[0, 1]
        print(f"GloVe->{name:6s} {k:5s} R2 {np.corrcoef(p,y)[0,1]**2:.3f} | corr delex {c(Z['delex'].to_numpy()):.2f} lexg {c(Z['lexg'].to_numpy()):.2f} nrc {c(Z['nrc'].to_numpy()):.2f} hot {c(Z['hot'].to_numpy()):.2f}")
n = np.expm1(G["nrc_hit_count_log"].to_numpy()[idx]); long = n >= 30
p = pl; print("R2 on long (n>=30) vs short (<5):", round(np.corrcoef(p[long], Z["delex"].to_numpy()[idx][long])[0,1]**2,3), round(np.corrcoef(p[n<5], Z["delex"].to_numpy()[idx][n<5])[0,1]**2,3))
