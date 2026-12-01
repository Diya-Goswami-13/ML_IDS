"""Turn raw run outputs into summary tables + pre-registered hypothesis verdicts. Usage: python scripts/summarize_results.py results/nsl_kdd_standard"""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.evaluation import f1_vs_rnn_area
from src.metrics import expected_cost, false_alerts_per_true_alert, wts

out = pathlib.Path(sys.argv[1]); M = pd.read_csv(out / "metrics_long.csv"); main = M[M.variant == "corr"]
WTS_CFG = {"default": (.5, .3, .2), "high_vol": (.4, .4, .2), "security": (.3, .2, .5), "balanced": (.5, .2, .3)}
cols = ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "r_nn"]
g = main[main.split != "val"].groupby(["split", "model"])[cols]; summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).join(g.size().rename("n_seeds")).reset_index()
summ.to_csv(out / "summary.csv", index=False)

# ---- WTS recomputed from actual outputs, over the paper's weight configs, + cost-based ranking
rows = []
for (split, model), d in main[main.split != "val"].groupby(["split", "model"]):
    r = {"split": split, "model": model, **{c: d[c].mean() for c in ("f1", "fpr", "recall", "fnr", "r_nn")}}
    for k, (a, b, c) in WTS_CFG.items(): r[f"wts_{k}"] = wts(r["f1"], r["fpr"], r["recall"], a, b, c)
    for pi in (0.5, 0.05, 0.01, 0.001):
        for ratio in (1, 10, 100): r[f"cost_pi{pi}_r{ratio}"] = expected_cost(r["fpr"], r["fnr"], pi, c_fn=ratio, c_fp=1.0)
    r["false_alerts_per_true_alert_pi0.001"] = false_alerts_per_true_alert(r["fpr"], r["recall"], 0.001); rows.append(r)
W = pd.DataFrame(rows); W.to_csv(out / "wts_and_cost.csv", index=False)
rank_rows = []
for split, d in W.groupby("split"):
    d = d[d.model != "dummy"].set_index("model"); ranks = {c: d[c].rank(ascending=False) for c in d.columns if c.startswith("wts_")} | {c: d[c].rank() for c in d.columns if c.startswith("cost_")} | {"f1": d["f1"].rank(ascending=False)}
    R = pd.DataFrame(ranks); rank_rows.append({"split": split, "kendall_wts_default_vs_f1": R["wts_default"].corr(R["f1"], method="kendall"),
        "kendall_wts_default_vs_wts_security": R["wts_default"].corr(R["wts_security"], method="kendall"),
        "kendall_wts_default_vs_cost_pi0.01_r10": R["wts_default"].corr(R["cost_pi0.01_r10"], method="kendall"),
        "kendall_wts_default_vs_cost_pi0.001_r100": R["wts_default"].corr(R["cost_pi0.001_r100"], method="kendall"),
        "top1_by_wts_default": R["wts_default"].idxmin(), "top1_by_cost_pi0.001_r100": R["cost_pi0.001_r100"].idxmin(), "top1_by_f1": R["f1"].idxmin()})
pd.DataFrame(rank_rows).to_csv(out / "rank_agreement.csv", index=False)

# ---- hypotheses
S = pd.read_csv(out / "threshold_sweep.csv"); St = pd.read_csv(out / "paired_stats.csv"); C = pd.read_csv(out / "calibration.csv"); V = {}
mean = lambda split, model, c: main[(main.split == split) & (main.model == model)][c].mean()
for split in ("test", "iid_test"):
    cs = [m for m in main.model.unique() if m.startswith("Cascade")]; best_single = max(("rf", "mlp"), key=lambda m: mean(split, m, "f1"))
    h1 = {}
    for cm in cs:
        ok = True
        for b in ("rf", "mlp"):
            r = St[(St.split == split) & (St.a == cm) & (St.b == b)].iloc[0]; ok &= bool(r.f1_ci_low > 0)
        h1[cm] = {"f1": mean(split, cm, "f1"), "f1_rf": mean(split, "rf", "f1"), "f1_nn": mean(split, "mlp", "f1"), "supported": bool(ok)}
    h2 = {cm: {"f1_delta_vs_always_nn": mean(split, cm, "f1") - mean(split, "mlp", "f1"), "invocation_reduction": 1 - mean(split, cm, "r_nn"),
               "supported": bool(mean(split, cm, "f1") >= mean(split, "mlp", "f1") - 0.005 and 1 - mean(split, cm, "r_nn") >= 0.80)} for cm in cs}
    V[split] = {"H1": h1, "H2": h2}
V["H3"] = {}
for split in ("test", "iid_test"):
    c = C[(C.variant == "corr") & (C.split == split) & (C.model == "RF")].groupby("calibrator")[["brier", "ece"]].mean()
    area = {cal: np.mean([f1_vs_rnn_area(d) for _, d in S[(S.variant == "corr") & (S.split == split) & (S.calibrator == cal)].groupby("seed")]) for cal in c.index}
    V["H3"][split] = {"brier": c.brier.to_dict(), "ece": c.ece.to_dict(), "f1_vs_rnn_area": area,
                      "supported": bool(any(c.brier[k] < c.brier["none"] and c.ece[k] < c.ece["none"] and area[k] > area["none"] for k in c.index if k != "none"))}
V["H4"] = {"H1_verdicts_agree": V["test"]["H1"].keys() == V["iid_test"]["H1"].keys() and all(V["test"]["H1"][k]["supported"] == V["iid_test"]["H1"][k]["supported"] for k in V["test"]["H1"]),
           "H2_verdicts_agree": all(V["test"]["H2"][k]["supported"] == V["iid_test"]["H2"][k]["supported"] for k in V["test"]["H2"])}
sing = [m for m in ("rf", "mlp", "hgb", "et") if m in main.model.unique()]; best = max(sing, key=lambda m: mean("iid_test", m, "accuracy"))
V["H5"] = {"best_standalone": best, "acc_iid": mean("iid_test", best, "accuracy"), "acc_shifted": mean("test", best, "accuracy"),
           "gap": mean("iid_test", best, "accuracy") - mean("test", best, "accuracy"), "supported": bool(mean("iid_test", best, "accuracy") - mean("test", best, "accuracy") > 0.05)}
V["H6"] = {"note": "see rank_agreement.csv; cascade/models Pareto-dominance check below"}
json.dump(V, open(out / "hypotheses.json", "w"), indent=2, default=str); print(json.dumps(V, indent=1, default=str)[:6000])
