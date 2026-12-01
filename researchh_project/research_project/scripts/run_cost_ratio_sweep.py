"""Descriptive (not pre-registered) measurement: inference cost of RF (varying trees) and MLP (varying width), 1 CPU core.
Models are trained only as far as needed to have realistic structure (MLP: 2 epochs; timing does not depend on convergence).
Break-even: cascade (RF on all + NN on fraction R) is faster than always-NN iff R < 1 - t_RF/t_NN.  Usage: python scripts/run_cost_ratio_sweep.py results/cost_ratio"""
import pathlib, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings("ignore"); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.benchmarking import single_record_latency, time_batch
from src.data_loading import NSL_CATEGORICAL, NSL_FEATURES, load_nsl_kdd
from src.preprocessing import ValidatedPreprocessor, build_preprocessor
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tr, te = load_nsl_kdd("data/KDDTrain+.txt", "data/KDDTest+.txt"); num = [c for c in NSL_FEATURES if c not in NSL_CATEGORICAL]
dev, _ = train_test_split(tr, test_size=0.2, stratify=tr.y, random_state=0); fit, _ = train_test_split(dev, test_size=0.25, stratify=dev.y, random_state=0)
pre = ValidatedPreprocessor(build_preprocessor(NSL_CATEGORICAL, num, "corr", seed=0), NSL_CATEGORICAL, num).fit(fit, fit.y); Zf, Zt = pre.transform(fit).to_numpy(float), pre.transform(te).to_numpy(float); yf = fit.y.to_numpy()
rows = []
def measure(kind, label, m):
    b = time_batch(lambda: m.predict_proba(Zt), repeats=3)["median_s"]; s = single_record_latency(m.predict_proba, Zt, n=200)["p50_ms"]
    rows.append(dict(kind=kind, config=label, batch_us_per_record=1e6 * b / len(Zt), single_p50_ms=s))
for nt in (25, 50, 100, 200): measure("RF", f"{nt} trees", RandomForestClassifier(n_estimators=nt, max_depth=30, n_jobs=1, random_state=0).fit(Zf, yf))
for h in ((128, 64, 32), (256, 128, 64), (512, 256, 128), (1024, 512, 256), (2048, 1024, 512)): measure("NN", "x".join(map(str, h)), MLPClassifier(hidden_layer_sizes=h, max_iter=2, early_stopping=False, random_state=0).fit(Zf[:20000], yf[:20000]))
C = pd.DataFrame(rows); C.to_csv(out / "component_costs.csv", index=False)
g = []
for r in C[C.kind == "RF"].itertuples():
    for n in C[C.kind == "NN"].itertuples():
        g.append(dict(rf=r.config, nn=n.config, batch_ratio_nn_over_rf=n.batch_us_per_record / r.batch_us_per_record, single_ratio_nn_over_rf=n.single_p50_ms / r.single_p50_ms,
                      breakeven_Rnn_batch=max(0.0, 1 - r.batch_us_per_record / n.batch_us_per_record), breakeven_Rnn_single=max(0.0, 1 - r.single_p50_ms / n.single_p50_ms)))
G = pd.DataFrame(g); G.to_csv(out / "breakeven.csv", index=False); pd.set_option("display.width", 200)
print(C.round(3).to_string(index=False)); print(); print(G[G.rf == "200 trees"].round(3).to_string(index=False)); print(); print(G[G.rf == "50 trees"].round(3).to_string(index=False))
