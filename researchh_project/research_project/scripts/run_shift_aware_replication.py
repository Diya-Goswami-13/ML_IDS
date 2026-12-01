"""PRE-REGISTERED REPLICATION (docs/08_preregistration_replication.md; seeds 10-12, one held-out type per family).
Shift-aware validation: whole attack TYPES are held out of `fit` and appear only in `val`, so calibration and the routing
threshold are selected on data that contain unseen attack types. KDDTest+ and the iid hold-out are used for scoring only.
Usage: python scripts/run_shift_aware_replication.py results/shift_aware_replication"""
import json, pathlib, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import baselines
from src.calibration import ProbabilityCalibrator
from src.cascade import assemble, confidence_from_prob
from src.data_loading import NSL_CATEGORICAL, NSL_FEATURES, load_nsl_kdd
from src.metrics import compute_metrics
from src.preprocessing import ValidatedPreprocessor, build_preprocessor
from src.threshold_selection import select_threshold, sweep, tau_grid

out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); R = pathlib.Path("results/nsl_kdd_standard")
hp = json.load(open(R / "hyperparameters_selected.json")); mc = {"n_trees": 200, "mlp_max_iter": 60}
tr, te = load_nsl_kdd("data/KDDTrain+.txt", "data/KDDTest+.txt"); num = [c for c in NSL_FEATURES if c not in NSL_CATEGORICAL]; rows, sels = [], []
for seed in (10, 11, 12):
    dev, iid = train_test_split(tr, test_size=0.2, stratify=tr.y, random_state=seed); rng = np.random.default_rng(seed + 1000)
    cnt = dev[dev.y == 1].label_name.value_counts(); held = set()
    for fam in ("DoS", "Probe", "R2L"):   # PRE-REGISTERED rule: one eligible type (>=30 dev rows) per family, alphabetical, chosen by rng(seed+1000)
        cand = sorted(t for t in cnt[cnt >= 30].index if dev[dev.label_name == t].family.iloc[0] == fam)
        if cand: held.add(str(rng.choice(cand)))
    atk_val = dev[dev.label_name.isin(held)]; rest = dev[~dev.label_name.isin(held)]
    norm_fit, norm_val = train_test_split(rest[rest.y == 0], test_size=0.25, random_state=seed)
    fit = pd.concat([rest[rest.y == 1], norm_fit]); val = pd.concat([atk_val, norm_val])
    assert not (set(fit.index) & set(val.index)) and not (set(fit.label_name[fit.y == 1]) & held)
    pre = ValidatedPreprocessor(build_preprocessor(NSL_CATEGORICAL, num, "corr", seed=seed), NSL_CATEGORICAL, num).fit(fit, fit.y)
    Z = {k: pre.transform(v).to_numpy(float) for k, v in dict(fit=fit, val=val, iid_test=iid, test=te).items()}; Y = {k: v.y.to_numpy() for k, v in dict(fit=fit, val=val, iid_test=iid, test=te).items()}
    rf = baselines.make_model("rf", hp["rf"], seed, mc).fit(Z["fit"], Y["fit"]); nn = baselines.make_model("mlp", hp["mlp"], seed, mc).fit(Z["fit"], Y["fit"])
    raw = {s: rf.predict_proba(Z[s])[:, 1] for s in ("val", "iid_test", "test")}; pn = {s: nn.predict_proba(Z[s])[:, 1] for s in raw}; nl = {s: (pn[s] >= .5).astype(int) for s in raw}
    ref = compute_metrics(Y["val"], nl["val"]); seen = te.label_name.isin(set(fit.label_name)).to_numpy(); atk = (Y["test"] == 1)
    for s in ("iid_test", "test"):
        for nm, pr in (("rf", (raw[s] >= .5).astype(int)), ("mlp", nl[s])): rows.append(dict(seed=seed, split=s, model=nm, tau=np.nan, r_nn=np.nan, unseen_recall=pr[atk & ~seen].mean() if s == "test" else np.nan, **compute_metrics(Y[s], pr)))
    for cname in ("none", "sigmoid", "isotonic"):
        cal = ProbabilityCalibrator(cname).fit(raw["val"], Y["val"]); p = {s: cal.transform(raw[s]) for s in raw}; conf = {s: confidence_from_prob(p[s]) for s in raw}; rl = {s: (p[s] >= .5).astype(int) for s in raw}
        grid = tau_grid(conf["val"]); sel = select_threshold(sweep(conf["val"], rl["val"], nl["val"], Y["val"], grid), ref); pts = [("valsel", sel["tau"])] + ([("orig", 0.75)] if cname == "none" else [])
        for s_ in ("iid_test", "test"):   # CONTROL: calibrated RF alone (tau=0.5 => the NN is never invoked)
            pr0 = rl[s_]; rows.append(dict(seed=seed, split=s_, model=f"RFcal[{cname}] (no NN)", tau=0.5, r_nn=0.0, unseen_recall=pr0[atk & ~seen].mean() if s_ == "test" else np.nan, **compute_metrics(Y[s_], pr0)))
        sels.append(dict(seed=seed, val_attack_share=float(Y["val"].mean()), fit_attack_share=float(Y["fit"].mean()), calibrator=cname, tau=sel["tau"], val_r_nn=sel["r_nn"], held_out_types=";".join(sorted(held))))
        for lab, tau in pts:
            for s in ("iid_test", "test"):
                pr, rt = assemble(conf[s], rl[s], nl[s], tau); rows.append(dict(seed=seed, split=s, model=f"Cascade[{cname},{lab}]", tau=tau, r_nn=rt.mean(), unseen_recall=pr[atk & ~seen].mean() if s == "test" else np.nan, **compute_metrics(Y[s], pr)))
    print(seed, "held-out types:", sorted(held), "| fit attack rows", int((fit.y == 1).sum()), "val attack rows", int((val.y == 1).sum()))
M = pd.DataFrame(rows); M.to_csv(out / "metrics_long.csv", index=False); pd.DataFrame(sels).to_csv(out / "threshold_selection.csv", index=False)
g = M.groupby(["split", "model"])[["accuracy", "recall", "fpr", "f1", "r_nn", "unseen_recall"]].mean().round(4); g.to_csv(out / "summary.csv"); pd.set_option("display.width", 200)
print(g.loc["test"].to_string()); print(); print(g.loc["iid_test"].to_string()); print(pd.DataFrame(sels)[["seed", "calibrator", "tau", "val_r_nn"]].round(3).to_string(index=False))
