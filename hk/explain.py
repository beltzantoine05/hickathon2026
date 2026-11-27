"""Model explanation via LightGBM SHAP contributions (no extra dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .models import Model


def explain(X: pd.DataFrame, y, n_fit: int = 200_000, n_explain: int = 20_000, top: int = 20) -> pd.DataFrame:
    """Mean |SHAP| per feature + direction (Spearman between feature value and its SHAP).
    Writes artifacts/reports/shap_top.csv and shap_top.png — ready for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = np.asarray(y)
    rng = np.random.default_rng(C.SEED)
    fit_idx = rng.choice(len(X), min(n_fit, len(X)), replace=False)
    m = Model("lgbm", params=dict(n_estimators=600, learning_rate=0.05)).fit(X.iloc[fit_idx], y[fit_idx])
    Xe = X.iloc[rng.choice(len(X), min(n_explain, len(X)), replace=False)]
    contrib = np.asarray(m.model.predict(Xe, pred_contrib=True))
    f = X.shape[1]
    multiclass = contrib.shape[1] != f + 1  # multiclass: (n, K*(f+1)) -> no single direction
    if multiclass:
        contrib = np.abs(contrib.reshape(len(Xe), -1, f + 1)).sum(1)
    sv = contrib[:, :f]
    res = pd.DataFrame({"mean_abs_shap": np.abs(sv).mean(0)}, index=X.columns)
    direction = []
    for j, c in enumerate(X.columns):
        v = Xe[c]
        direction.append(pd.Series(sv[:, j]).corr(pd.Series(v.to_numpy(dtype=float)), method="spearman")
                         if pd.api.types.is_numeric_dtype(v) and not multiclass else np.nan)
    res["direction"] = direction
    res = res.sort_values("mean_abs_shap", ascending=False)
    out = C.ART_DIR / "reports"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "shap_top.csv")
    t = res.head(top)[::-1]
    plt.figure(figsize=(7, 0.32 * len(t) + 1))
    plt.barh(t.index, t.mean_abs_shap, color=["#c0392b" if d > 0 else "#2c7fb8" for d in t.direction.fillna(0)])
    plt.xlabel("mean |SHAP|  (red: higher value -> higher prediction)")
    plt.tight_layout()
    plt.savefig(out / "shap_top.png", dpi=160)
    return res.head(top)
