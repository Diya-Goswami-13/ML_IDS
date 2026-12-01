"""Baseline classifiers, candidate grids (<=3 per model => equal tuning budget) and score helpers."""
from __future__ import annotations
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from .neural_network import build_mlp


class SubsampledSVC:
    """RBF-SVM fitted on a stratified subsample (<= n_max rows); full SVC is O(n^2) and infeasible on 1 core. Disclosed deviation."""
    def __init__(self, C=10.0, gamma=0.01, n_max=15000, seed=0): self.C, self.gamma, self.n_max, self.seed = C, gamma, n_max, seed
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed); y = np.asarray(y)
        if len(y) > self.n_max:
            idx = np.concatenate([rng.choice(np.where(y == c)[0], int(self.n_max * (y == c).mean()), replace=False) for c in (0, 1)]); X, y = X[idx], y[idx]
        self.m_ = SVC(C=self.C, gamma=self.gamma, kernel="rbf", cache_size=500).fit(X, y); return self
    def predict(self, X): return self.m_.predict(X)
    def decision_function(self, X): return self.m_.decision_function(X)


def candidates(name: str) -> list[dict]:
    return {"lr": [{"C": c} for c in (0.1, 1.0, 10.0)], "dt": [{"max_depth": d} for d in (10, 20, None)],
            "rf": [{"min_samples_leaf": l} for l in (1, 2, 5)], "et": [{"min_samples_leaf": l} for l in (1, 2, 5)],
            "hgb": [{"learning_rate": l} for l in (0.05, 0.1, 0.2)],
            "svm": [{"C": 10.0, "gamma": 0.01}, {"C": 1.0, "gamma": "scale"}, {"C": 10.0, "gamma": "scale"}],
            "mlp": [{"alpha": a} for a in (1e-4, 1e-3, 1e-2)]}.get(name, [{}])


def make_model(name: str, hp: dict, seed: int, cfg: dict):
    nt = cfg.get("n_trees", 200)
    if name == "dummy": return DummyClassifier(strategy="prior")
    if name == "lr": return LogisticRegression(max_iter=500, **hp)
    if name == "nb": return GaussianNB()
    if name == "dt": return DecisionTreeClassifier(random_state=seed, **hp)
    if name == "rf": return RandomForestClassifier(n_estimators=nt, max_depth=30, n_jobs=1, random_state=seed, **hp)
    if name == "et": return ExtraTreesClassifier(n_estimators=nt, n_jobs=1, random_state=seed, **hp)
    if name == "hgb": return HistGradientBoostingClassifier(max_iter=cfg.get("hgb_iter", 200), random_state=seed, **hp)
    if name == "svm": return SubsampledSVC(seed=seed, n_max=cfg.get("svm_n_max", 15000), **hp)
    if name == "knn": return KNeighborsClassifier(n_neighbors=5, n_jobs=1)
    if name == "mlp": return build_mlp(seed=seed, max_iter=cfg.get("mlp_max_iter", 60), **hp)
    raise ValueError(f"unknown model {name!r}")


def positive_scores(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)

def hard_labels(model, X) -> np.ndarray:
    return np.asarray(model.predict(X)).astype(int)
