"""Uniform wrapper around LightGBM, XGBoost, CatBoost and a linear baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

DEFAULTS = {
    "lgbm": dict(n_estimators=20000, learning_rate=0.03, num_leaves=127, min_child_samples=50,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1),
    "xgb": dict(n_estimators=20000, learning_rate=0.03, max_depth=8, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0, tree_method="hist",
                enable_categorical=True, max_cat_to_onehot=1),
    "cat": dict(iterations=20000, learning_rate=0.05, depth=8, l2_leaf_reg=3.0, verbose=0),
    "linear": dict(alpha=1.0),
}
EARLY_STOP = 200


class Model:
    """fit(X, y, X_val, y_val) / predict(X) -> values or probabilities."""

    def __init__(self, name: str, task: str | None = None, params: dict | None = None):
        if name not in DEFAULTS:
            raise ValueError(f"unknown model {name}; choose from {list(DEFAULTS)}")
        self.name, self.task = name, task or C.TASK
        self.params = {**DEFAULTS[name], **(params or {})}
        self.model = None
        self.columns: list[str] = []

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, X_val=None, y_val=None) -> "Model":
        self.columns = list(X.columns)
        getattr(self, f"_fit_{self.name}")(X, y, X_val, y_val)
        return self

    def _fit_lgbm(self, X, y, Xv, yv):
        import lightgbm as lgb
        cls = lgb.LGBMRegressor if self.task == "regression" else lgb.LGBMClassifier
        self.model = cls(**self.params, random_state=C.SEED)
        kw = {}
        if Xv is not None:
            kw = dict(eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        self.model.fit(X, y, **kw)

    def _fit_xgb(self, X, y, Xv, yv):
        import xgboost as xgb
        cls = xgb.XGBRegressor if self.task == "regression" else xgb.XGBClassifier
        p = dict(self.params, random_state=C.SEED)
        if C.USE_GPU:
            p["device"] = "cuda"
        if Xv is not None:
            p["early_stopping_rounds"] = EARLY_STOP
        self.model = cls(**p)
        self.model.fit(X, y, eval_set=[(Xv, yv)] if Xv is not None else None, verbose=False)

    def _cat_frame(self, X):
        X = X.copy()
        for c in self.cat_cols:
            X[c] = X[c].astype("object").where(X[c].notna(), "NA").astype(str)
        return X

    def _fit_cat(self, X, y, Xv, yv):
        from catboost import CatBoostClassifier, CatBoostRegressor
        self.cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        p = dict(self.params, random_seed=C.SEED)
        if C.USE_GPU:
            p["task_type"] = "GPU"
        if self.task == "multiclass":
            p.setdefault("loss_function", "MultiClass")
        cls = CatBoostRegressor if self.task == "regression" else CatBoostClassifier
        self.model = cls(**p, cat_features=self.cat_cols)
        ev = (self._cat_frame(Xv), yv) if Xv is not None else None
        self.model.fit(self._cat_frame(X), y, eval_set=ev,
                       early_stopping_rounds=EARLY_STOP if ev else None)

    def _fit_linear(self, X, y, Xv, yv):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        nums = [c for c in X.columns if c not in cats]
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), nums),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore", max_categories=30)), cats),
        ])
        est = (Ridge(alpha=self.params["alpha"]) if self.task == "regression"
               else LogisticRegression(C=1 / self.params["alpha"], max_iter=2000))
        Xs = X.copy()
        for c in cats:
            Xs[c] = Xs[c].astype("object")
        self.model = make_pipeline(pre, est).fit(Xs, y)

    # -------------------------------------------------------------- predict
    def predict(self, X) -> np.ndarray:
        X = X[self.columns]
        if self.name == "cat":
            X = self._cat_frame(X)
        if self.name == "linear":
            X = X.copy()
            for c in X.columns:
                if isinstance(X[c].dtype, pd.CategoricalDtype):
                    X[c] = X[c].astype("object")
        if self.task == "regression":
            return np.asarray(self.model.predict(X), dtype=float)
        proba = self.model.predict_proba(X)
        return proba[:, 1] if self.task == "binary" else proba

    @property
    def best_iteration(self) -> int | None:
        try:
            if self.name == "lgbm":
                return int(self.model.best_iteration_) or None
            if self.name == "xgb":
                return int(self.model.best_iteration) + 1
            if self.name == "cat":
                return int(self.model.get_best_iteration()) + 1
        except Exception:
            return None
        return None

    def importance(self) -> pd.Series | None:
        """Gain importance (None for the linear model)."""
        if self.name == "lgbm":
            vals = self.model.booster_.feature_importance("gain")
        elif self.name == "xgb":
            d = self.model.get_booster().get_score(importance_type="gain")
            vals = [d.get(c, 0.0) for c in self.columns]
        elif self.name == "cat":
            vals = self.model.get_feature_importance()
        else:
            return None
        return pd.Series(vals, index=self.columns, dtype=float)


def iterations_param(name: str) -> str:
    return "iterations" if name == "cat" else "n_estimators"
