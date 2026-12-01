import numpy as np, pytest
from src import metrics as M

def test_known_confusion_example():
    y = [1, 1, 1, 0, 0, 0, 0, 0]; p = [1, 1, 0, 1, 0, 0, 0, 0]
    assert M.confusion_counts(y, p) == (4, 1, 1, 2)
    m = M.compute_metrics(y, p)
    assert m["precision"] == pytest.approx(2/3) and m["recall"] == pytest.approx(2/3) and m["f1"] == pytest.approx(2/3)
    assert m["fpr"] == pytest.approx(0.2) and m["accuracy"] == pytest.approx(0.75)

def test_wts_known_value_and_manuscript_discrepancy():
    # printed formula on the manuscript's rounded cascade values gives 0.6825, not the reported 0.687
    assert M.wts(0.981, 0.012, 0.978) == pytest.approx(0.6825, abs=1e-9)
    assert abs(0.687 - M.wts(0.981, 0.012, 0.978)) > 0.0005

def test_wts_bounds_and_weight_validation():
    assert M.wts(1, 0, 1) == pytest.approx(0.7)             # best case with default weights
    assert M.wts(0, 1, 0) == pytest.approx(-0.3)            # worst case
    with pytest.raises(ValueError): M.wts(.5, .5, .5, 0.5, 0.5, 0.5)
    with pytest.raises(ValueError): M.wts(.5, .5, .5, -0.1, 0.6, 0.5)

def test_zero_denominator_convention():
    m = M.compute_metrics([0, 0, 0], [0, 0, 0])             # no positives at all
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1"] == 0 and m["fpr"] == 0 and m["accuracy"] == 1
    m = M.compute_metrics([1, 1], [1, 1]); assert m["fpr"] == 0 and m["f1"] == 1   # no negatives

def test_cost_and_alert_ratio():
    assert M.false_alerts_per_true_alert(0.05, 1.0, 0.001) == pytest.approx(49.95)
    assert M.expected_cost(0.1, 0.2, 0.5, c_fn=10, c_fp=1) == pytest.approx(0.5*10*0.2 + 0.5*0.1)
    assert M.expected_cost(0.1, 0.2, 0.5, nn_rate=0.2, c_nn=3) == pytest.approx(0.5*10*0.2 + 0.05 + 0.6)
    with pytest.raises(ValueError): M.expected_cost(0.1, 0.1, 1.5)
    assert M.false_alerts_per_true_alert(0.1, 0.0, 0.1) == float("inf")

def test_brier_and_ece():
    assert M.brier_score([1, 0], [1.0, 0.0]) == 0 and M.brier_score([1, 0], [0.0, 1.0]) == 1
    rng = np.random.default_rng(0); p = rng.uniform(0.5, 1, 20000); y = (rng.uniform(size=p.size) < p).astype(int)
    assert M.expected_calibration_error(y, p) < 0.02        # well calibrated by construction
    assert M.expected_calibration_error(np.zeros(100, int), np.full(100, 0.99)) > 0.9   # confidently wrong
