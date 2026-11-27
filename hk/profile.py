"""Compact data profile written to artifacts/reports/profile.md (token-cheap for agents)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import features_only, is_cat_like, load_test, load_train, split_xy
from .features import clean_names


def _cat_to_category(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if is_cat_like(df[c]):
            df[c] = df[c].astype("object").astype("category")
    return df


def adversarial_validation(X: pd.DataFrame, Xt: pd.DataFrame, n: int = 100_000):
    """AUC of a train-vs-test classifier (~0.5 = same distribution) + most drifting features."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    cols = [c for c in X.columns if c in Xt.columns]
    a = X[cols].sample(min(n, len(X)), random_state=C.SEED)
    b = Xt[cols].sample(min(n, len(Xt)), random_state=C.SEED)
    Z = _cat_to_category(pd.concat([a, b], ignore_index=True))
    lab = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=63, verbose=-1)
    p = cross_val_predict(clf, Z, lab, cv=3, method="predict_proba")[:, 1]
    imp = pd.Series(clf.fit(Z, lab).booster_.feature_importance("gain"), index=cols)
    return roc_auc_score(lab, p), imp.sort_values(ascending=False).head(10)


def profile(nrows: int | None = None) -> str:
    tr, te = load_train(nrows), load_test(nrows)
    X, y = split_xy(tr)
    X, Xt = clean_names(X), clean_names(features_only(te))
    L = [f"# Data profile ({'sample ' + str(nrows) if nrows else 'full'})",
         f"- train {tr.shape}, test {te.shape}, memory {tr.memory_usage(deep=True).sum() / 1e9:.2f} GB",
         f"- dtypes: {X.dtypes.astype(str).value_counts().to_dict()}"]
    only_tr = sorted(set(X.columns) - set(Xt.columns))
    only_te = sorted(set(Xt.columns) - set(X.columns))
    if only_tr or only_te:
        L.append(f"- columns only in train: {only_tr[:20]} | only in test: {only_te[:20]}")

    L.append(f"\n## Target `{C.TARGET}` ({C.TASK}, metric {C.METRIC})")
    if C.TASK == "regression":
        d = y.describe()
        L.append(f"mean {d['mean']:.4g} | std {d['std']:.4g} | min {d['min']:.4g} | q25 {d['25%']:.4g} | "
                 f"median {d['50%']:.4g} | q75 {d['75%']:.4g} | max {d['max']:.4g} | skew {y.skew():.3f} | "
                 f"missing {y.isna().mean():.2%}")
    else:
        L.append(y.value_counts(normalize=True).head(20).round(4).to_string())

    miss = pd.DataFrame({"train": X.isna().mean(), "test": Xt.reindex(columns=X.columns).isna().mean()})
    miss = miss.sort_values("train", ascending=False)
    L.append(f"\n## Missing values — {int((miss.train > 0).sum())} cols with NaN, "
             f"{int((miss.train > 0.5).sum())} cols > 50%")
    L.append(miss.head(25).round(3).to_string())

    const = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    L.append(f"\n## Constant columns ({len(const)}): {const[:30]}")
    samp = X.sample(min(len(X), 200_000), random_state=C.SEED)
    L.append(f"- duplicated rows in a 200k sample: {int(samp.duplicated().sum())}")

    cats = [c for c in X.columns if is_cat_like(X[c])]
    if cats:
        card = pd.DataFrame({"n_unique": X[cats].nunique(),
                             "top_share": [X[c].value_counts(normalize=True).iloc[0] if X[c].notna().any() else np.nan
                                           for c in cats]}).sort_values("n_unique", ascending=False)
        L.append(f"\n## Categorical columns ({len(cats)})")
        L.append(card.head(25).round(3).to_string())

    if C.TASK in ("regression", "binary"):
        nums = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        idx = samp.index
        yy = y.loc[idx]
        yy = yy.astype(float) if C.TASK == "regression" else (yy == sorted(y.dropna().unique())[-1]).astype(float)
        corr = samp[nums].corrwith(yy, method="spearman").dropna()
        top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(25)
        L.append("\n## Top Spearman correlations with target (200k sample) — check the top ones for LEAKAGE")
        L.append(top.round(4).to_string())

    auc, drift = adversarial_validation(X, Xt)
    L.append(f"\n## Adversarial validation: AUC = {auc:.3f} "
             f"({'train/test look alike' if auc < 0.6 else 'DISTRIBUTION SHIFT — adapt the CV'})")
    L.append(drift.round(1).to_string())

    text = "\n".join(L)
    out = C.ART_DIR / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.md").write_text(text)
    return text
