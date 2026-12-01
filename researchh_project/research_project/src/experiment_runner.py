"""Configuration-driven experiment pipeline (NSL-KDD). Writes machine-readable CSV/JSON to out_dir.
Protocol: see docs/02_preregistration.md. The final test sets are touched only for scoring."""
from __future__ import annotations
import json, logging, pathlib, shutil, time
import joblib, numpy as np, pandas as pd, yaml
from sklearn.model_selection import train_test_split
from . import baselines, benchmarking as bm, statistical_analysis as sa
from .calibration import ProbabilityCalibrator
from .cascade import RFNNCascade, assemble, confidence_from_prob
from .data_loading import NSL_CATEGORICAL, NSL_FEATURES, file_sha256, load_nsl_kdd, overlap_report
from .evaluation import family_recall
from .metrics import brier_score, compute_metrics, expected_calibration_error
from .preprocessing import ValidatedPreprocessor, build_preprocessor
from .threshold_selection import select_threshold, sweep, tau_grid

log = logging.getLogger("runner")


def _fit_select(name, Z, Y, hp_store, cfg, seed, tune):
    """Fit `name`; on first encounter choose among <=3 candidates by validation F1 (val only), then reuse that choice."""
    mc = cfg["model_cfg"]
    if name in hp_store:
        t = time.perf_counter(); m = baselines.make_model(name, hp_store[name], seed, mc).fit(Z["fit"], Y["fit"]); return m, time.perf_counter() - t
    cands = baselines.candidates(name) if tune else baselines.candidates(name)[:1]
    best = None
    for hp in cands:
        t = time.perf_counter(); m = baselines.make_model(name, hp, seed, mc).fit(Z["fit"], Y["fit"]); ft = time.perf_counter() - t
        f1 = compute_metrics(Y["val"], baselines.hard_labels(m, Z["val"]))["f1"] if len(cands) > 1 else 0.0
        log.info("  %s %s val_f1=%.4f fit=%.1fs", name, hp, f1, ft)
        if best is None or f1 > best[0]: best = (f1, hp, m, ft)
    hp_store[name] = best[1]; return best[2], best[3]


def run(cfg_path: str, out_dir: str) -> pathlib.Path:
    cfg = yaml.safe_load(open(cfg_path)); out = pathlib.Path(out_dir); (out / "artifacts").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[logging.FileHandler(out / "run.log"), logging.StreamHandler()])
    shutil.copy(cfg_path, out / "config_used.yaml"); T0 = time.perf_counter()
    tr_all, te_all = load_nsl_kdd(cfg["data"]["train"], cfg["data"]["test"])
    sub = cfg["subsample"]
    if sub["train_frac"] < 1: tr_all = tr_all.groupby("y", group_keys=False).sample(frac=sub["train_frac"], random_state=12345).reset_index(drop=True)
    if sub["test_frac"] < 1: te_all = te_all.groupby("y", group_keys=False).sample(frac=sub["test_frac"], random_state=12345).reset_index(drop=True)
    num = [c for c in NSL_FEATURES if c not in NSL_CATEGORICAL]; seen_types = set(tr_all.label_name)
    json.dump({"mode": cfg["mode"], "overlap": overlap_report(tr_all, te_all, NSL_FEATURES), "env": bm.environment_info(),
               "sha256": {k: file_sha256(v) for k, v in cfg["data"].items()}, "train_rows_used": len(tr_all), "test_rows_used": len(te_all),
               "unseen_attack_types_in_test": sorted(set(te_all.label_name) - seen_types)}, open(out / "run_metadata.json", "w"), indent=2)
    hp_store: dict = {}; R = {k: [] for k in ("metrics", "sweep", "calib", "fam", "eff", "stat", "sel", "fit")}; first = cfg["seeds"][0]; main = cfg["main_variant"]
    casc_cfg = cfg["cascade"]; preds_dump = {}
    for seed in cfg["seeds"]:
        dev, iid = train_test_split(tr_all, test_size=cfg["iid_frac"], stratify=tr_all.y, random_state=seed)
        fit, val = train_test_split(dev, test_size=cfg["val_frac"], stratify=dev.y, random_state=seed)
        frames = {"fit": fit, "val": val, "iid_test": iid, "test": te_all}; Y = {k: v.y.to_numpy() for k, v in frames.items()}
        assert not (set(fit.index) & set(val.index)) and not (set(dev.index) & set(iid.index)), "partition overlap"
        for variant in [main] + (cfg["ablation_variants"] if seed in cfg["ablation_seeds"] else []):
            is_main = variant == main; log.info("=== seed %s variant %s ===", seed, variant)
            pre = ValidatedPreprocessor(build_preprocessor(NSL_CATEGORICAL, num, variant, seed=seed), NSL_CATEGORICAL, num).fit(fit, fit.y)
            Z = {k: pre.transform(v).to_numpy(dtype=float) for k, v in frames.items()}
            if seed == first: pre.feature_report().to_csv(out / f"feature_report_{variant}.csv", index=False)
            fitted, preds = {}, {}
            names = cfg["models"] if is_main else ["rf", "mlp"]
            for name in names:
                if name in cfg["heavy_models"] and seed not in cfg["heavy_seeds"]: continue
                model, ft = _fit_select(name, Z, Y, hp_store, cfg, seed, cfg["tune"]); fitted[name] = model
                R["fit"].append(dict(seed=seed, variant=variant, model=name, fit_time_s=ft, hyperparameters=json.dumps(hp_store[name], default=str),
                                     n_features=Z["fit"].shape[1], n_iter=getattr(model, "n_iter_", np.nan)))
                for s in ("val", "iid_test", "test"):
                    pred, sc = baselines.hard_labels(model, Z[s]), baselines.positive_scores(model, Z[s]); preds[(name, s)] = pred
                    R["metrics"].append(dict(seed=seed, variant=variant, split=s, model=name, tau=np.nan, r_nn=np.nan, **compute_metrics(Y[s], pred, sc)))
            if "rf" not in fitted or "mlp" not in fitted: continue
            rf, nn = fitted["rf"], fitted["mlp"]
            raw = {s: rf.predict_proba(Z[s])[:, 1] for s in ("val", "iid_test", "test")}; pnn = {s: nn.predict_proba(Z[s])[:, 1] for s in raw}
            nnlab = {s: (pnn[s] >= 0.5).astype(int) for s in raw}; ref_val = compute_metrics(Y["val"], nnlab["val"]); cals = {}
            for s in ("iid_test", "test"):
                R["calib"].append(dict(seed=seed, variant=variant, split=s, model="NN", calibrator="none", brier=brier_score(Y[s], pnn[s]), ece=expected_calibration_error(Y[s], pnn[s])))
            for cname in casc_cfg["calibrators"]:
                cal = ProbabilityCalibrator(cname).fit(raw["val"], Y["val"]); cals[cname] = cal
                p = {s: cal.transform(raw[s]) for s in raw}; conf = {s: confidence_from_prob(p[s]) for s in raw}; rfl = {s: (p[s] >= 0.5).astype(int) for s in raw}
                grid = tau_grid(conf["val"]); sel = select_threshold(sweep(conf["val"], rfl["val"], nnlab["val"], Y["val"], grid), ref_val, casc_cfg["delta_recall"], casc_cfg["delta_fpr"])
                for s in raw:
                    sw = sweep(conf[s], rfl[s], nnlab[s], Y[s], grid); sw.insert(0, "split", s); sw.insert(0, "calibrator", cname); sw.insert(0, "variant", variant); sw.insert(0, "seed", seed); R["sweep"].append(sw)
                    if s != "val": R["calib"].append(dict(seed=seed, variant=variant, split=s, model="RF", calibrator=cname, brier=brier_score(Y[s], p[s]), ece=expected_calibration_error(Y[s], p[s])))
                points = [("valsel", sel["tau"])] + ([("orig", casc_cfg["tau_fixed"])] if cname == "none" else [])
                for lab, tau in points:
                    mname = f"Cascade[{cname},{lab}]"
                    for s in raw:
                        pred, routed = assemble(conf[s], rfl[s], nnlab[s], tau); preds[(mname, s)] = pred
                        R["metrics"].append(dict(seed=seed, variant=variant, split=s, model=mname, tau=tau, r_nn=float(routed.mean()),
                                                 **compute_metrics(Y[s], pred, np.where(routed, pnn[s], p[s]))))
                    R["sel"].append(dict(seed=seed, variant=variant, model=mname, calibrator=cname, rule=lab, tau=tau, val_r_nn=sel["r_nn"] if lab == "valsel" else np.nan, feasible=sel["feasible"]))
                    if is_main and seed == first and cname in ("none", "sigmoid") and tau < 1.0:   # real cascade must equal the offline simulation
                        c = RFNNCascade(rf, nn, cal, tau); o = c.predict_detailed(Z["test"]); sim, rt = assemble(conf["test"], rfl["test"], nnlab["test"], tau)
                        R["sel"][-1]["real_equals_simulated"] = bool((o.y_pred == sim).all() and c.nn_calls_ == int(rt.sum()))
            if is_main:
                for (mn, s), pr in preds.items():
                    if s == "val": continue
                    fam = frames[s].family.to_numpy(); seen = frames[s].label_name.isin(seen_types).to_numpy()
                    R["fam"].append(dict(seed=seed, split=s, model=mn, **family_recall(fam, seen, pr)))
                if seed == first:
                    preds_dump = {f"{mn}|{s}": pr for (mn, s), pr in preds.items() if s != "val"}
                    for s in ("iid_test", "test"): preds_dump[f"y|{s}"] = Y[s]; preds_dump[f"family|{s}"] = frames[s].family.to_numpy(); preds_dump[f"p_rf_raw|{s}"] = raw[s]; preds_dump[f"p_nn|{s}"] = pnn[s]
                    # ---- statistics (paired, same rows) ----
                    for s in ("iid_test", "test"):
                        tests = []
                        for cm in [m for m in {k[0] for k in preds if k[1] == s} if m.startswith("Cascade")]:
                            for bm_name in ("rf", "mlp"):
                                mc = sa.mcnemar_exact(Y[s], preds[(cm, s)], preds[(bm_name, s)])
                                row = dict(split=s, a=cm, b=bm_name, **mc)
                                for met in ("f1", "recall", "fpr"):
                                    b = sa.paired_bootstrap(Y[s], preds[(cm, s)], preds[(bm_name, s)], met, cfg["bootstrap"], seed); row[f"{met}_diff"], row[f"{met}_ci_low"], row[f"{met}_ci_high"] = b["diff_mean"], b["ci_low"], b["ci_high"]
                                tests.append(row)
                        adj = sa.holm([t["p_value"] for t in tests])
                        for t, a in zip(tests, adj): t["p_holm"] = a; R["stat"].append(t)
                    # ---- efficiency ----
                    ef = cfg["efficiency"]; Xt = Z["test"]; sels = {r["model"]: r for r in R["sel"] if r["seed"] == seed and r["variant"] == variant}
                    cas = {"Cascade[none,orig]": RFNNCascade(rf, nn, cals["none"], casc_cfg["tau_fixed"]), "Cascade[none,valsel]": RFNNCascade(rf, nn, cals["none"], sels["Cascade[none,valsel]"]["tau"])}
                    comps = {"RF": lambda X: rf.predict_proba(X), "NN": lambda X: nn.predict_proba(X), **{k: (lambda X, c=c: c.predict_detailed(X)) for k, c in cas.items()}}
                    if "hgb" in fitted: comps["HGB"] = lambda X: fitted["hgb"].predict_proba(X)
                    for k, fn in comps.items():
                        b = bm.time_batch(lambda: fn(Xt), ef["repeats"]); sr = bm.single_record_latency(fn, Xt, ef["single_n"])
                        rr = float(cas[k].predict_detailed(Xt).routed.mean()) if k in cas else (1.0 if k == "NN" else np.nan)
                        R["eff"].append(dict(component=k, n_test=len(Xt), batch_median_s=b["median_s"], batch_iqr_s=b["iqr_s"], batch_us_per_record=1e6 * b["median_s"] / len(Xt),
                                             batch_throughput_rps=len(Xt) / b["median_s"], single_p50_ms=sr["p50_ms"], single_p95_ms=sr["p95_ms"], r_nn=rr,
                                             peak_py_mem_mb=bm.peak_python_memory_mb(lambda: fn(Xt))))
                    t = bm.time_batch(lambda: pre.transform(frames["test"]), ef["repeats"]); R["eff"].append(dict(component="preprocessing", n_test=len(Xt), batch_median_s=t["median_s"], batch_us_per_record=1e6 * t["median_s"] / len(Xt)))
                    joblib.dump({"preprocessor": pre, "rf": rf, "nn": nn, "calibrators": cals, "selected": sels, "seed": seed, "hyperparameters": hp_store, "env": bm.environment_info()},
                                out / "artifacts" / f"cascade_seed{seed}.joblib", compress=3)
    for k, name in (("metrics", "metrics_long"), ("sweep", "threshold_sweep"), ("calib", "calibration"), ("fam", "per_family"), ("eff", "efficiency"), ("stat", "paired_stats"), ("sel", "threshold_selection"), ("fit", "fit_info")):
        (pd.concat(R[k]) if k == "sweep" else pd.DataFrame(R[k])).to_csv(out / f"{name}.csv", index=False)
    np.savez_compressed(out / "predictions_seed0.npz", **preds_dump); json.dump(hp_store, open(out / "hyperparameters_selected.json", "w"), indent=2, default=str)
    log.info("DONE in %.1f s", time.perf_counter() - T0); return out
