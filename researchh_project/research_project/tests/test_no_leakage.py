import numpy as np, pandas as pd, pytest
from sklearn.model_selection import train_test_split
from src import statistical_analysis as sa
from src.data_loading import NSL_COLUMNS, SchemaError, load_cicids2017, load_nsl_kdd, validate_columns
from src.preprocessing import ValidatedPreprocessor, build_preprocessor
from tests.test_preprocessing import CAT, NUM, frame

def test_fitted_statistics_depend_only_on_training_data():
    tr = frame(300, 0); p1 = ValidatedPreprocessor(build_preprocessor(CAT, NUM, "corr"), CAT, NUM).fit(tr, np.zeros(300))
    mean_before = p1.pipeline.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_.copy()
    for shift in (0.0, 50.0): p1.transform(frame(100, 5, shift))          # transforming wildly different test data...
    mean_after = p1.pipeline.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_
    assert np.array_equal(mean_before, mean_after)                         # ...never changes fitted state

def test_leaky_workflow_differs_from_correct_workflow():
    tr, te = frame(300, 0), frame(300, 1, shift=5.0)
    good = ValidatedPreprocessor(build_preprocessor(CAT, NUM, "full"), CAT, NUM).fit(tr, np.zeros(300))
    leaky = ValidatedPreprocessor(build_preprocessor(CAT, NUM, "full"), CAT, NUM).fit(pd.concat([tr, te]), np.zeros(600))
    g = good.pipeline.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_
    l = leaky.pipeline.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_
    assert not np.allclose(g, l)                                           # test data would have shifted the scaler

def test_stratified_partitions_are_disjoint_and_preserve_prevalence():
    df = pd.DataFrame({"x": range(2000), "y": (np.arange(2000) % 5 == 0).astype(int)})
    dev, iid = train_test_split(df, test_size=0.2, stratify=df.y, random_state=0); fit, val = train_test_split(dev, test_size=0.25, stratify=dev.y, random_state=0)
    assert not (set(fit.index) & set(val.index) | set(fit.index) & set(iid.index) | set(val.index) & set(iid.index))
    assert len(fit) + len(val) + len(iid) == 2000 and all(abs(d.y.mean() - 0.2) < 0.01 for d in (fit, val, iid))

def test_statistics_helpers():
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 2000); a = np.where(rng.uniform(size=2000) < 0.95, y, 1 - y); b = np.where(rng.uniform(size=2000) < 0.85, y, 1 - y)
    mc = sa.mcnemar_exact(y, a, b); assert mc["p_value"] < 1e-6 and mc["a_only_correct"] > mc["b_only_correct"]
    d = sa.paired_bootstrap(y, a, b, "accuracy", 300, 0); assert d["ci_low"] > 0
    same = sa.paired_bootstrap(y, a, a, "f1", 100, 0); assert same["diff_mean"] == 0 and same["ci_low"] == same["ci_high"] == 0
    assert sa.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06]) and sa.mcnemar_exact([1, 0], [1, 0], [1, 0])["p_value"] == 1.0

def test_nsl_loader_schema_and_labels(tmp_path):
    row = lambda lab: ",".join(["0", "tcp", "http", "SF"] + ["0"] * 37 + [lab, "20"])
    good = tmp_path / "g.txt"; good.write_text("\n".join([row("normal"), row("neptune")]) + "\n")
    tr, _ = load_nsl_kdd(good, good); assert tr.y.tolist() == [0, 1] and tr.family.tolist() == ["normal", "DoS"] and tr.shape[1] == len(NSL_COLUMNS) + 2
    bad = tmp_path / "b.txt"; bad.write_text(row("brand_new_attack") + "\n")
    with pytest.raises(SchemaError): load_nsl_kdd(bad, bad)

def test_cicids_loader_on_synthetic_fixture(tmp_path):
    csv = " Destination Port, Flow Duration, Label\n80,10,BENIGN\n80,inf,DoS Hulk\n22,5,Web Attack \ufffd XSS\n"
    (tmp_path / "Wednesday-workingHours.csv").write_text(csv, encoding="latin1", errors="replace")
    df = load_cicids2017(tmp_path); assert df.y.tolist() == [0, 1, 1] and set(df.capture_day) == {"Wednesday"}
    assert df.family.tolist() == ["benign", "DoS", "WebAttack"] and df["Flow Duration"].isna().sum() == 1
    (tmp_path / "x").mkdir(); (tmp_path / "x" / "a.csv").write_text("a,b\n1,2\n")
    with pytest.raises(SchemaError): load_cicids2017(tmp_path / "x")
    with pytest.raises(FileNotFoundError): load_cicids2017(tmp_path / "nothing")
    with pytest.raises(SchemaError): validate_columns(pd.DataFrame({"a": [1]}), ["a", "b"])
