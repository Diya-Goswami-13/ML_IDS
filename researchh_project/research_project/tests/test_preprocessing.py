import numpy as np, pandas as pd, pytest
from src.data_loading import SchemaError
from src.preprocessing import FeatureReducer, ValidatedPreprocessor, build_preprocessor

def frame(n=300, seed=0, shift=0.0):
    r = np.random.default_rng(seed); a = r.normal(shift, 1, n)
    return pd.DataFrame({"a": a, "b": a * 2 + r.normal(0, 0.01, n), "c": r.normal(size=n), "const": 1.0,
                         "big": np.abs(r.normal(size=n)) * 1e5, "proto": r.choice(["tcp", "udp"], n)})

NUM, CAT = ["a", "b", "c", "const", "big"], ["proto"]

def test_constant_and_correlated_features_removed_with_reason():
    pre = ValidatedPreprocessor(build_preprocessor(CAT, NUM, "corr"), CAT, NUM).fit(frame(), np.zeros(300))
    rep = pre.feature_report().set_index("feature")
    assert rep.loc["const", "status"] == "removed" and "constant" in rep.loc["const", "reason"]
    assert rep.loc["b", "status"] == "removed" and "rho" in rep.loc["b", "reason"] and rep.loc["a", "status"] == "kept"

def test_full_variant_keeps_correlated_features():
    pre = ValidatedPreprocessor(build_preprocessor(CAT, NUM, "full"), CAT, NUM).fit(frame(), np.zeros(300))
    assert {"a", "b"} <= set(pre.pipeline.named_steps["reduce"].kept_)

def test_unknown_category_and_missing_values_handled():
    tr = frame(); pre = ValidatedPreprocessor(build_preprocessor(CAT, NUM, "corr"), CAT, NUM).fit(tr, np.zeros(300))
    te = frame(50, 1); te.loc[0, "proto"] = "icmp"; te.loc[1, "a"] = np.nan; te.loc[2, "c"] = np.inf
    te = te.replace([np.inf], np.nan)
    out = pre.transform(te); assert np.isfinite(out.to_numpy()).all()

def test_schema_failure_is_loud():
    pre = ValidatedPreprocessor(build_preprocessor(CAT, NUM, "corr"), CAT, NUM).fit(frame(), np.zeros(300))
    with pytest.raises(SchemaError): pre.transform(frame().drop(columns=["c"]))

def test_top_k_importance_selection():
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(400, 8)), columns=list("abcdefgh")); y = (X["a"] + X["b"] > 0).astype(int)
    red = FeatureReducer(corr_threshold=None, top_k=2, seed=0).fit(X, y); assert set(red.kept_) == {"a", "b"}
    assert all("RF importance" in v for v in red.removed_.values())
