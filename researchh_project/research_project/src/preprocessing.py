"""Leakage-safe preprocessing. Every learned quantity (medians, scaler moments, one-hot vocabularies, constant/correlated
feature sets, importance ranking) is fitted on the `fit` partition only, inside an sklearn Pipeline."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data_loading import SchemaError, validate_columns


class SkewLog1p(BaseEstimator, TransformerMixin):
    """log1p on numeric columns whose *training* min >= 0 and max > max_threshold (heavy-tailed byte/duration counts)."""
    def __init__(self, max_threshold: float = 1000.0): self.max_threshold = max_threshold
    def fit(self, X, y=None):
        X = pd.DataFrame(X); self.columns_ = list(X.columns)
        self.log_cols_ = [c for c in X.columns if X[c].min() >= 0 and X[c].max() > self.max_threshold]; return self
    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.log_cols_: X[c] = np.log1p(X[c].clip(lower=0))
        return X
    def get_feature_names_out(self, input_features=None): return np.array(self.columns_)


class FeatureReducer(BaseEstimator, TransformerMixin):
    """Constant filter -> Pearson filter (|rho| > corr_threshold; keep the first member of each correlated group)
    -> optional top-k Random-Forest importance. Records why each feature was removed."""
    def __init__(self, corr_threshold: float | None = 0.95, top_k: int | None = None, seed: int = 0):
        self.corr_threshold, self.top_k, self.seed = corr_threshold, top_k, seed
    def fit(self, X, y=None):
        X = pd.DataFrame(X); self.input_features_ = list(X.columns); self.removed_: dict[str, str] = {}
        keep = [c for c in X.columns if X[c].std(ddof=0) > 0]
        for c in set(X.columns) - set(keep): self.removed_[c] = "constant on training data"
        if self.corr_threshold is not None and len(keep) > 1:
            corr = X[keep].corr().abs().fillna(0.0).to_numpy(); kept_idx: list[int] = []
            for j, c in enumerate(keep):
                hit = next((i for i in kept_idx if corr[i, j] > self.corr_threshold), None)
                if hit is None: kept_idx.append(j)
                else: self.removed_[c] = f"|rho|={corr[hit, j]:.3f} > {self.corr_threshold} with {keep[hit]}"
            keep = [keep[i] for i in kept_idx]
        if self.top_k is not None and len(keep) > self.top_k:
            if y is None: raise ValueError("top_k selection needs y")
            rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=1, random_state=self.seed).fit(X[keep], y)
            order = np.argsort(-rf.feature_importances_)
            for r, i in enumerate(order):
                if r >= self.top_k: self.removed_[keep[i]] = f"rank {r + 1} by RF importance (> top_k={self.top_k})"
            keep = [keep[i] for i in sorted(order[: self.top_k])]
        self.kept_ = keep; return self
    def transform(self, X):
        X = pd.DataFrame(X); missing = [c for c in self.kept_ if c not in X.columns]
        if missing: raise SchemaError(f"FeatureReducer: missing columns {missing[:5]}")
        return X[self.kept_]
    def get_feature_names_out(self, input_features=None): return np.array(self.kept_)


def build_preprocessor(categorical, numeric, variant="corr", corr_threshold=0.95, top_k=30, seed=0) -> Pipeline:
    """variant: 'full' (constant filter only) | 'corr' (+ correlation filter) | 'corr_rf' (+ top-k RF importance)."""
    if variant not in {"full", "corr", "corr_rf"}: raise ValueError(f"unknown feature-set variant {variant!r}")
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("skew", SkewLog1p()), ("scale", StandardScaler())]); num.set_output(transform="pandas")
    ct = ColumnTransformer([("num", num, list(numeric)), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(categorical))],
                           verbose_feature_names_out=False); ct.set_output(transform="pandas")
    red = FeatureReducer(None if variant == "full" else corr_threshold, top_k if variant == "corr_rf" else None, seed)
    return Pipeline([("columns", ct), ("reduce", red)])


class ValidatedPreprocessor:
    """Pipeline + input-schema check so incompatible data fails loudly at inference time."""
    def __init__(self, pipeline: Pipeline, categorical, numeric): self.pipeline, self.categorical, self.numeric = pipeline, list(categorical), list(numeric)
    @property
    def required(self) -> list[str]: return self.numeric + self.categorical
    def fit(self, df, y): validate_columns(df, self.required, "preprocessor.fit"); self.pipeline.fit(df[self.required], y); return self
    def transform(self, df) -> pd.DataFrame: validate_columns(df, self.required, "preprocessor.transform"); return self.pipeline.transform(df[self.required])
    def feature_report(self) -> pd.DataFrame:
        red = self.pipeline.named_steps["reduce"]
        return pd.DataFrame([{"feature": f, "status": "kept", "reason": ""} for f in red.kept_] +
                            [{"feature": f, "status": "removed", "reason": r} for f, r in red.removed_.items()])
