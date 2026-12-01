import numpy as np, pytest
from src.calibration import ProbabilityCalibrator
from src.cascade import RFNNCascade, assemble, confidence_from_prob, route_mask
from src.metrics import compute_metrics
from src.threshold_selection import select_threshold, sweep, tau_grid

class StubRF:
    def __init__(self, p): self.p = np.asarray(p, float)
    def predict_proba(self, X): return np.c_[1 - self.p, self.p]
class StubNN:
    def __init__(self, p): self.p, self.seen = p, []
    def predict_proba(self, X): self.seen.append(len(X)); return np.c_[np.full(len(X), 1 - self.p), np.full(len(X), self.p)]

X = np.arange(8).reshape(4, 2)
P = [0.99, 0.60, 0.10, 0.45]            # conf = [.99, .60, .90, .55]; tau=.75 routes rows 1 and 3

def test_manual_trace_original_cascade():
    nn = StubNN(1.0); c = RFNNCascade(StubRF(P), nn, tau=0.75); o = c.predict_detailed(X)
    assert o.routed.tolist() == [False, True, False, True]
    assert o.y_pred.tolist() == [1, 1, 0, 1]                  # rows 1,3 decided by the NN (always says attack)
    assert nn.seen == [2] and c.nn_calls_ == 2                # NN only ever saw the 2 routed rows
    assert np.isnan(o.p_nn[0]) and o.p_nn[1] == 1.0 and o.nn_rate == 0.5

def test_extreme_thresholds():
    nn = StubNN(0.0); never = RFNNCascade(StubRF(P), nn, tau=0.5).predict_detailed(X); assert not never.routed.any() and nn.seen == []
    always = RFNNCascade(StubRF(P), nn, tau=np.inf).predict_detailed(X); assert always.routed.all() and (always.y_pred == 0).all()

def test_margin_and_maxprob_are_equivalent_in_binary_case():
    a = RFNNCascade(StubRF(P), StubNN(1.0), tau=0.75, confidence="maxprob").predict_detailed(X)
    b = RFNNCascade(StubRF(P), StubNN(1.0), tau=0.75, confidence="margin").predict_detailed(X)
    assert (a.routed == b.routed).all()
    with pytest.raises(ValueError): confidence_from_prob(np.array([.5]), "entropy")

def test_assemble_matches_class():
    p = np.array(P); conf = confidence_from_prob(p); y, r = assemble(conf, (p >= .5).astype(int), np.ones(4, int), 0.75)
    assert y.tolist() == [1, 1, 0, 1] and r.tolist() == route_mask(conf, 0.75).tolist()

def test_sweep_routing_rate_monotone_and_endpoints():
    rng = np.random.default_rng(0); p = rng.uniform(size=500); y = (rng.uniform(size=500) < p).astype(int)
    conf = confidence_from_prob(p); sw = sweep(conf, (p >= .5).astype(int), y, y, tau_grid(conf))   # perfect "NN" = truth
    assert (np.diff(sw.r_nn.to_numpy()) >= 0).all() and sw.r_nn.iloc[0] == 0 and sw.r_nn.iloc[-1] == 1
    assert sw.f1.iloc[-1] == 1.0                                                        # routing everything to a perfect NN

def test_threshold_selection_uses_constraint_and_minimises_rate():
    rng = np.random.default_rng(1); p = np.clip(rng.beta(0.5, 0.5, 4000), 0.001, 0.999); y = (rng.uniform(size=4000) < p).astype(int)
    conf = confidence_from_prob(p); rfl = (p >= .5).astype(int); nnl = y.copy()
    sw = sweep(conf, rfl, nnl, y, tau_grid(conf)); ref = compute_metrics(y, nnl)
    sel = select_threshold(sw, ref, 0.01, 0.01); row = sw.iloc[(sw.tau - sel["tau"]).abs().argmin()]
    assert row.recall >= ref["recall"] - 0.01 - 1e-12 and row.fpr <= ref["fpr"] + 0.01 + 1e-12
    ok = sw[(sw.recall >= ref["recall"] - 0.01) & (sw.fpr <= ref["fpr"] + 0.01)]; assert sel["r_nn"] == ok.r_nn.min()

def test_calibrators_are_monotone_and_fit_only_on_given_data():
    rng = np.random.default_rng(2); p = rng.uniform(size=2000); y = (rng.uniform(size=2000) < p ** 2).astype(int)
    for m in ("sigmoid", "isotonic"):
        cal = ProbabilityCalibrator(m).fit(p, y); q = cal.transform(np.linspace(0, 1, 101)); assert (np.diff(q) >= -1e-12).all() and q.min() >= 0 and q.max() <= 1
    with pytest.raises(RuntimeError): ProbabilityCalibrator("sigmoid").transform([0.5])
    with pytest.raises(ValueError): ProbabilityCalibrator("platt2")
