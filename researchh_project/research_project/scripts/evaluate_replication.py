"""Evaluates the pre-registered hypotheses R1-R4 (docs/08_preregistration_replication.md). Usage: python scripts/evaluate_replication.py results/shift_aware_replication"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.metrics import expected_cost
out = pathlib.Path(sys.argv[1]); M = pd.read_csv(out / "metrics_long.csv"); T = M[M.split == "test"]; S = pd.read_csv(out / "threshold_selection.csv")
get = lambda model, col: T[T.model == model].sort_values("seed")[col].to_numpy()
f1 = lambda m: get(m, "f1"); V = {}
V["R1"] = {c: {"f1_ctl": f1(f"RFcal[{c}] (no NN)").round(4).tolist(), "f1_rf": f1("rf").round(4).tolist(), "f1_nn": f1("mlp").round(4).tolist(),
               "consistent_gt_rf": bool((f1(f"RFcal[{c}] (no NN)") > f1("rf")).all()), "consistent_gt_nn": bool((f1(f"RFcal[{c}] (no NN)") > f1("mlp")).all())} for c in ("sigmoid", "isotonic")}
V["R1"]["supported"] = any(v["consistent_gt_rf"] and v["consistent_gt_nn"] for v in V["R1"].values() if isinstance(v, dict))
V["R2"] = {c: {"mean_cascade_minus_control_f1": float((f1(f"Cascade[{c},valsel]") - f1(f"RFcal[{c}] (no NN)")).mean()), "per_seed": (f1(f"Cascade[{c},valsel]") - f1(f"RFcal[{c}] (no NN)")).round(4).tolist()} for c in ("sigmoid", "isotonic")}
V["R2"]["supported"] = all(v["mean_cascade_minus_control_f1"] <= 0.01 for v in V["R2"].values())
ctl, nn = "RFcal[sigmoid] (no NN)", "mlp"; cost = lambda m, pi: float(np.mean([expected_cost(f, 1 - r, pi, 10, 1) for f, r in zip(get(m, "fpr"), get(m, "recall"))]))
V["R3"] = {"fpr_ctl": float(get(ctl, "fpr").mean()), "fpr_nn": float(get(nn, "fpr").mean()), "fpr_gap": float(get(ctl, "fpr").mean() - get(nn, "fpr").mean()),
           "cost_ctl_pi0.5": cost(ctl, .5), "cost_nn_pi0.5": cost(nn, .5), "cost_ctl_pi0.01": cost(ctl, .01), "cost_nn_pi0.01": cost(nn, .01)}
V["R3"]["supported"] = bool(V["R3"]["fpr_gap"] >= 0.03 and V["R3"]["cost_ctl_pi0.5"] < V["R3"]["cost_nn_pi0.5"] and V["R3"]["cost_ctl_pi0.01"] > V["R3"]["cost_nn_pi0.01"])
sg = S[S.calibrator == "sigmoid"]; V["R4"] = {"tau_sigmoid": sg.tau.round(3).tolist(), "n_gt_0.5": int((sg.tau > 0.5).sum()), "supported": bool((sg.tau > 0.5).sum() >= 2)}
V["held_out_types"] = {int(r.seed): r.held_out_types for r in S.drop_duplicates("seed").itertuples()}
rows = []
for m in T.model.unique():
    d = T[T.model == m]; r = {"model": m, "f1": d.f1.mean(), "recall": d.recall.mean(), "fpr": d.fpr.mean(), "r_nn": d.r_nn.mean(), "unseen_recall": d.unseen_recall.mean()}
    for pi in (0.5, 0.01): r[f"cost_pi{pi}"] = float(np.mean([expected_cost(f, 1 - rc, pi, 10, 1) for f, rc in zip(d.fpr, d.recall)]))
    rows.append(r)
pd.DataFrame(rows).round(4).sort_values("f1", ascending=False).to_csv(out / "summary_cost.csv", index=False)
json.dump(V, open(out / "hypotheses.json", "w"), indent=1); print(json.dumps(V, indent=1)); print(pd.DataFrame(rows).round(4).sort_values("f1", ascending=False).to_string(index=False))
