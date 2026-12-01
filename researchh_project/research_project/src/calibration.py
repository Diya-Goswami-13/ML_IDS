"""Post-hoc probability calibration, fitted on validation data only."""
from __future__ import annotations
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
_EPS = 1e-6


class ProbabilityCalibrator:
    """method in {"none","sigmoid","isotonic"}. sigmoid = Platt scaling on logit(p); isotonic = monotone step map.
    fit() must receive data NOT used to train the underlying classifier."""
    def __init__(self, method: str = "none") -> None:
        if method not in {"none", "sigmoid", "isotonic"}: raise ValueError(f"unknown calibration method {method!r}")
        self.method, self._m = method, None
    @staticmethod
    def _logit(p): p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS); return np.log(p / (1 - p)).reshape(-1, 1)
    def fit(self, p, y) -> "ProbabilityCalibrator":
        if self.method == "sigmoid": self._m = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p), np.asarray(y).astype(int))
        elif self.method == "isotonic": self._m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(p, float), np.asarray(y, float))
        return self
    def transform(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        if self.method == "none": return p
        if self._m is None: raise RuntimeError("calibrator not fitted")
        return self._m.predict_proba(self._logit(p))[:, 1] if self.method == "sigmoid" else self._m.predict(p)
