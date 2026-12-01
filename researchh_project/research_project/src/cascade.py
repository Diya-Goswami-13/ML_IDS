"""RF -> NN selective-routing cascade.
  p = calibrated RF P(attack|x);  conf(x) = max(p,1-p) (or margin |2p-1|);  r(x) = 1[conf(x) < tau]  (1 => NN invoked)
  C(x) = 1[p_NN(x) >= 0.5] if r(x)=1 else 1[p(x) >= 0.5].   The NN is evaluated ONLY on routed rows (real invocation counts)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .calibration import ProbabilityCalibrator

def confidence_from_prob(p, kind: str = "maxprob") -> np.ndarray:
    p = np.asarray(p, float)
    if kind == "maxprob": return np.maximum(p, 1 - p)
    if kind == "margin": return np.abs(2 * p - 1)
    raise ValueError(f"unknown confidence kind {kind!r}")

def route_mask(conf, tau: float) -> np.ndarray:
    """True where the NN is invoked. tau=0.5 (maxprob) -> never; tau=inf -> always."""
    return np.asarray(conf) < tau

def assemble(conf, rf_label, nn_label, tau):
    """Offline simulation from precomputed arrays (threshold sweeps). Returns (y_pred, routed)."""
    routed = route_mask(conf, tau); return np.where(routed, nn_label, rf_label).astype(int), routed

@dataclass
class CascadeOutput:
    y_pred: np.ndarray; p_rf: np.ndarray; conf: np.ndarray; routed: np.ndarray; p_nn: np.ndarray   # p_nn NaN where not routed
    @property
    def nn_rate(self) -> float: return float(self.routed.mean())

class RFNNCascade:
    def __init__(self, rf, nn, calibrator: ProbabilityCalibrator | None = None, tau: float = 0.75, confidence: str = "maxprob"):
        self.rf, self.nn, self.tau, self.confidence = rf, nn, tau, confidence
        self.calibrator = calibrator or ProbabilityCalibrator("none"); self.nn_calls_ = 0
    def predict_detailed(self, X: np.ndarray) -> CascadeOutput:
        p = self.calibrator.transform(self.rf.predict_proba(X)[:, 1]); conf = confidence_from_prob(p, self.confidence)
        tau = self.tau if self.confidence == "maxprob" else 2 * self.tau - 1      # same operating point on the margin scale
        routed = route_mask(conf, tau); y = (p >= 0.5).astype(int); p_nn = np.full(len(p), np.nan)
        if routed.any():
            p_nn[routed] = self.nn.predict_proba(X[routed])[:, 1]; y[routed] = (p_nn[routed] >= 0.5).astype(int); self.nn_calls_ += int(routed.sum())
        return CascadeOutput(y, p, conf, routed, p_nn)
    def predict(self, X: np.ndarray) -> np.ndarray: return self.predict_detailed(X).y_pred
