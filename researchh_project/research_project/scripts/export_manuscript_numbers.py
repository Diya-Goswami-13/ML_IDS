"""Exports every number used in the manuscript from result files -> paper/manuscript_numbers.json and paper/results_tables.csv"""
import json, pathlib, sys
import numpy as np, pandas as pd
R = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/nsl_kdd_standard"); OUT = pathlib.Path("paper"); OUT.mkdir(exist_ok=True)
S = pd.read_csv(R/"summary.csv"); P = pd.read_csv(R/"paired_stats.csv"); E = pd.read_csv(R/"efficiency.csv"); F = pd.read_csv(R/"per_family.csv")
C = pd.read_csv(R/"calibration.csv"); H = json.load(open(R/"hypotheses.json")); RA = pd.read_csv(R/"rank_agreement.csv"); meta = json.load(open(R/"run_metadata.json"))
W = pd.read_csv(R/"wts_and_cost.csv"); FI = pd.read_csv(R/"fit_info.csv"); ML = pd.read_csv(R/"metrics_long.csv"); A4 = pd.read_csv("results/audit/table4_wts_audit.csv"); A6 = pd.read_csv("results/audit/table6_wts_audit.csv")
f = lambda x, d=4: f"{x:.{d}f}"; pct = lambda x, d=1: f"{100*x:.{d}f}"
LAB = {"lr": "Logistic regression", "nb": "Gaussian NB", "dt": "Decision tree", "knn": "kNN (k=5)*", "svm": "SVM (RBF, 15k subsample)*", "et": "Extra-trees", "hgb": "HistGradientBoosting", "rf": "Random forest", "mlp": "NN (MLP)",
       "Cascade[none,orig]": "Cascade, raw, τ=0.75 (original)", "Cascade[none,valsel]": "Cascade, raw, val-selected τ", "Cascade[sigmoid,valsel]": "Cascade, sigmoid, val-selected τ", "Cascade[isotonic,valsel]": "Cascade, isotonic, val-selected τ"}
g = lambda sp, m: S[(S.split == sp) & (S.model == m)].iloc[0]
rows = []
for m, lab in LAB.items():
    t, i = g("test", m), g("iid_test", m); sd = lambda r: "" if np.isnan(r.f1_sd) else f" ± {r.f1_sd:.3f}"
    rows.append([lab, str(int(t.n_seeds)), f(t.accuracy_mean, 3), f(t.recall_mean, 3), f(t.fpr_mean, 3), f(t.f1_mean, 3) + sd(t), f(i.f1_mean, 4), "" if np.isnan(t.r_nn_mean) else f(t.r_nn_mean, 3)])
T1 = rows
ps = P[P.split == "test"]; T2 = []
for a in ("Cascade[none,orig]", "Cascade[none,valsel]", "Cascade[sigmoid,valsel]", "Cascade[isotonic,valsel]"):
    for b in ("rf", "mlp"):
        r = ps[(ps.a == a) & (ps.b == b)].iloc[0]; T2.append([{"Cascade[none,orig]": "raw, τ=.75 (orig)", "Cascade[none,valsel]": "raw, val-sel", "Cascade[sigmoid,valsel]": "sigmoid, val-sel", "Cascade[isotonic,valsel]": "isotonic, val-sel"}[a], {"rf": "RF", "mlp": "NN"}[b], f"{r.f1_diff:+.4f} [{r.f1_ci_low:+.4f}, {r.f1_ci_high:+.4f}]", f"{r.recall_diff:+.4f}", f"{r.fpr_diff:+.4f}", f"{r.p_holm:.3g}"])
Fm = F[F.split == "test"].groupby("model").mean(numeric_only=True); T4 = []
for m in ("rf", "hgb", "mlp", "svm", "dt", "Cascade[none,orig]", "Cascade[sigmoid,valsel]"):
    r = Fm.loc[m]; T4.append([LAB[m].replace("Cascade, ", "Casc. "), *[f(r[c], 3) for c in ("normal_specificity", "DoS_recall", "Probe_recall", "R2L_recall", "U2R_recall", "seen_attack_types_recall", "unseen_attack_types_recall")]])
nz = lambda v, d: "" if pd.isna(v) else f(v, d)
T3 = [[r["component"], nz(r["batch_us_per_record"], 2), nz(r["single_p50_ms"], 3), nz(r["r_nn"], 3), nz(r["peak_py_mem_mb"], 1)] for _, r in E.iterrows()]
Cm = C[(C.variant == "corr") & (C.model == "RF")].groupby(["calibrator", "split"])[["brier", "ece"]].mean(); T5 = [[c, f(Cm.loc[(c, "iid_test")].brier, 4), f(Cm.loc[(c, "iid_test")].ece, 4), f(Cm.loc[(c, "test")].brier, 4), f(Cm.loc[(c, "test")].ece, 4)] for c in ("none", "sigmoid", "isotonic")]
pd.DataFrame(T1, columns=["model", "seeds", "acc_shifted", "recall_shifted", "fpr_shifted", "f1_shifted", "f1_iid", "r_nn_shifted"]).to_csv(OUT/"results_tables.csv", index=False)
o, rf, nn = "Cascade[none,orig]", "rf", "mlp"; s = lambda sp, m, c: g(sp, m)[c]
po = ps[(ps.a == o) & (ps.b == rf)].iloc[0]; pn = ps[(ps.a == o) & (ps.b == nn)].iloc[0]; ef = E.set_index("component")
N = dict(
 audit_t4=int(A4.beyond_rounding.sum()), audit_t6=int((A6.abs_diff > 0.0005).sum()), n_train=meta["train_rows_used"], n_test=meta["test_rows_used"], ov=meta["overlap"], unseen_types=len(meta["unseen_attack_types_in_test"]),
 env=meta["env"], rf_f1_t=f(s("test", rf, "f1_mean"), 3), nn_f1_t=f(s("test", nn, "f1_mean"), 3), o_f1_t=f(s("test", o, "f1_mean"), 3), o_f1_t_sd=f(s("test", o, "f1_sd"), 3), o_acc_t=f(s("test", o, "accuracy_mean"), 3),
 o_fpr_t=pct(s("test", o, "fpr_mean"), 2), o_rec_t=pct(s("test", o, "recall_mean"), 1), o_rnn_t=pct(s("test", o, "r_nn_mean"), 1), o_red_t=pct(1 - s("test", o, "r_nn_mean"), 1), o_rnn_i=pct(s("iid_test", o, "r_nn_mean"), 2), o_red_i=pct(1 - s("iid_test", o, "r_nn_mean"), 1),
 rf_f1_i=f(s("iid_test", rf, "f1_mean"), 4), nn_f1_i=f(s("iid_test", nn, "f1_mean"), 4), o_f1_i=f(s("iid_test", o, "f1_mean"), 4), o_acc_i=pct(s("iid_test", o, "accuracy_mean"), 2), o_fpr_i=pct(s("iid_test", o, "fpr_mean"), 2),
 hgb_f1_i=f(s("iid_test", "hgb", "f1_mean"), 4), nb_f1_t=f(s("test", "nb", "f1_mean"), 3), best_f1_t_model=S[(S.split == "test") & (S.model != "dummy")].sort_values("f1_mean").iloc[-1].model,
 d_o_rf=f"{po.f1_diff:+.3f}", ci_o_rf=f"[{po.f1_ci_low:+.3f}, {po.f1_ci_high:+.3f}]", d_o_nn=f"{pn.f1_diff:+.3f}", ci_o_nn=f"[{pn.f1_ci_low:+.3f}, {pn.f1_ci_high:+.3f}]",
 batch_rf=f(ef.loc["RF"].batch_us_per_record, 2), batch_nn=f(ef.loc["NN"].batch_us_per_record, 2), batch_ratio=f(ef.loc["RF"].batch_us_per_record / ef.loc["NN"].batch_us_per_record, 1),
 single_rf=f(ef.loc["RF"].single_p50_ms, 2), single_nn=f(ef.loc["NN"].single_p50_ms, 3), single_ratio=f(ef.loc["RF"].single_p50_ms / ef.loc["NN"].single_p50_ms, 0),
 casc_batch=f(ef.loc["Cascade[none,orig]"].batch_us_per_record, 2), casc_single=f(ef.loc["Cascade[none,orig]"].single_p50_ms, 2),
 unseen_rf=f(Fm.loc["rf"].unseen_attack_types_recall, 2), unseen_nn=f(Fm.loc["mlp"].unseen_attack_types_recall, 2), unseen_o=f(Fm.loc["Cascade[none,orig]"].unseen_attack_types_recall, 2), unseen_n=int(F[(F.split == "test") & (F.seed == 0)].iloc[0].unseen_attack_types_n),
 seen_n=int(F[(F.split == "test") & (F.seed == 0)].iloc[0].seen_attack_types_n), r2l_rf=f(Fm.loc["rf"].R2L_recall, 3), r2l_nn=f(Fm.loc["mlp"].R2L_recall, 3), r2l_o=f(Fm.loc["Cascade[none,orig]"].R2L_recall, 3),
 h5=H["H5"], h5_gap=f(H["H5"]["gap"], 3), h5_iid=f(H["H5"]["acc_iid"], 4), h5_sh=f(H["H5"]["acc_shifted"], 3),
 h1_t=sum(v["supported"] for v in H["test"]["H1"].values()), h2_t=sum(v["supported"] for v in H["test"]["H2"].values()), h3_t=H["H3"]["test"]["supported"], h3_i=H["H3"]["iid_test"]["supported"], h4=H["H4"],
 kt_f1=f(RA.kendall_wts_default_vs_f1.min(), 2), kt_cost=f(RA["kendall_wts_default_vs_cost_pi0.001_r100"].min(), 2), kt_cost_max=f(RA["kendall_wts_default_vs_cost_pi0.01_r10"].max(), 2),
 top_cost_iid=RA[RA.split == "iid_test"]["top1_by_cost_pi0.001_r100"].iloc[0], top_wts_iid=RA[RA.split == "iid_test"].top1_by_wts_default.iloc[0],
 fit_rf=f(FI[(FI.seed == 0) & (FI.variant == "corr") & (FI.model == "rf")].fit_time_s.iloc[0], 1), fit_nn=f(FI[(FI.seed == 0) & (FI.variant == "corr") & (FI.model == "mlp")].fit_time_s.iloc[0], 1),
 nn_iter=f"{int(FI[FI.model=='mlp'].n_iter.str.strip('[]').astype(int).min())}–{int(FI[FI.model=='mlp'].n_iter.str.strip('[]').astype(int).max())}",
 f1_full_nn=f(ML[(ML.split == "test") & (ML.seed == 0) & (ML.variant == "full") & (ML.model == "mlp")].f1.iloc[0], 3), f1_corr_nn=f(ML[(ML.split == "test") & (ML.seed == 0) & (ML.variant == "corr") & (ML.model == "mlp")].f1.iloc[0], 3),
 f1_k30_nn=f(ML[(ML.split == "test") & (ML.seed == 0) & (ML.variant == "corr_rf") & (ML.model == "mlp")].f1.iloc[0], 3),
 f1_full_rf=f(ML[(ML.split == "test") & (ML.seed == 0) & (ML.variant == "full") & (ML.model == "rf")].f1.iloc[0], 3), f1_corr_rf=f(ML[(ML.split == "test") & (ML.seed == 0) & (ML.variant == "corr") & (ML.model == "rf")].f1.iloc[0], 3),
 T1=T1, T2=T2, T3=T3, T4=T4, T5=T5)
json.dump(N, open(OUT/"manuscript_numbers.json", "w"), indent=1, default=str); print("exported", len(N), "fields"); print({k: N[k] for k in ("o_f1_t", "rf_f1_t", "nn_f1_t", "o_rnn_t", "d_o_rf", "ci_o_rf", "d_o_nn", "batch_ratio", "single_ratio", "unseen_n", "h1_t", "h2_t", "h3_t", "h3_i", "kt_f1", "kt_cost", "nn_iter", "best_f1_t_model")})

SA = pathlib.Path("results/shift_aware"); sm = pd.read_csv(SA/"metrics_long.csv"); st = pd.read_csv(SA/"threshold_selection.csv"); sc = pd.read_csv(SA/"cost_repricing.csv").set_index("model")
sat = sm[sm.split == "test"].groupby("model")[["recall", "fpr", "f1", "r_nn"]].mean(); SAL = {"rf": "RF", "mlp": "NN", "Cascade[none,orig]": "Cascade raw, τ=.75", "Cascade[sigmoid,valsel]": "Cascade sigmoid, val-sel", "RFcal[sigmoid] (no NN)": "RF sigmoid-cal., no NN (control)", "Cascade[isotonic,valsel]": "Cascade isotonic, val-sel", "RFcal[isotonic] (no NN)": "RF isotonic-cal., no NN (control)"}
T6 = [[lab, f(sat.loc[m].f1, 3), f(sat.loc[m].recall, 3), f(sat.loc[m].fpr, 3), "" if pd.isna(sat.loc[m].r_nn) else f(sat.loc[m].r_nn, 3), f(sc.loc[m]["cost_pi0.5_cFN10"], 3), f(sc.loc[m]["cost_pi0.01_cFN10"], 3)] for m, lab in SAL.items()]
sg = st[st.calibrator == "sigmoid"]; N.update(T6=T6, sa_sig_f1=f(sat.loc["Cascade[sigmoid,valsel]"].f1, 3), sa_sig_rec=f(sat.loc["Cascade[sigmoid,valsel]"].recall, 3), sa_sig_fpr=f(sat.loc["Cascade[sigmoid,valsel]"].fpr, 3), sa_sig_rnn=f(sat.loc["Cascade[sigmoid,valsel]"].r_nn, 3),
  sa_nn_f1=f(sat.loc["mlp"].f1, 3), sa_rf_f1=f(sat.loc["rf"].f1, 3), sa_ctl_f1=f(sat.loc["RFcal[sigmoid] (no NN)"].f1, 3), sa_ctl_rec=f(sat.loc["RFcal[sigmoid] (no NN)"].recall, 3), sa_ctl_fpr=f(sat.loc["RFcal[sigmoid] (no NN)"].fpr, 3),
  sa_cost_nn_01=f(sc.loc["mlp"]["cost_pi0.01_cFN10"], 3), sa_cost_ctl_01=f(sc.loc["RFcal[sigmoid] (no NN)"]["cost_pi0.01_cFN10"], 3), sa_cost_nn_05=f(sc.loc["mlp"]["cost_pi0.5_cFN10"], 3), sa_cost_ctl_05=f(sc.loc["RFcal[sigmoid] (no NN)"]["cost_pi0.5_cFN10"], 3),
  sa_tau_lo=f(sg.tau.min(), 2), sa_tau_hi=f(sg.tau.max(), 2), sa_vr_lo=f(100 * sg.val_r_nn.min(), 1), sa_vr_hi=f(100 * sg.val_r_nn.max(), 1), sa_val_share=f"{100*st.val_attack_share.min():.0f}–{100*st.val_attack_share.max():.0f}")
json.dump(N, open(OUT/"manuscript_numbers.json", "w"), indent=1, default=str); print("shift-aware fields added")

RP = pathlib.Path("results/shift_aware_replication"); rh = json.load(open(RP/"hypotheses.json")); rs = pd.read_csv(RP/"summary_cost.csv").set_index("model")
N.update(rep_ctl_f1=f(rs.loc["RFcal[sigmoid] (no NN)"].f1, 3), rep_ctl_fpr=f(rs.loc["RFcal[sigmoid] (no NN)"].fpr, 3), rep_sig_f1=f(rs.loc["Cascade[sigmoid,valsel]"].f1, 3), rep_sig_rnn=f(rs.loc["Cascade[sigmoid,valsel]"].r_nn, 3),
  rep_iso_f1=f(rs.loc["Cascade[isotonic,valsel]"].f1, 3), rep_isoctl_f1=f(rs.loc["RFcal[isotonic] (no NN)"].f1, 3), rep_nn_f1=f(rs.loc["mlp"].f1, 3), rep_rf_f1=f(rs.loc["rf"].f1, 3), rep_nn_fpr=f(rs.loc["mlp"].fpr, 3),
  rep_cost_ctl_05=f(rs.loc["RFcal[sigmoid] (no NN)"]["cost_pi0.5"], 3), rep_cost_nn_05=f(rs.loc["mlp"]["cost_pi0.5"], 3), rep_cost_ctl_01=f(rs.loc["RFcal[sigmoid] (no NN)"]["cost_pi0.01"], 3), rep_cost_nn_01=f(rs.loc["mlp"]["cost_pi0.01"], 3),
  rep_r2_sig=f(rh["R2"]["sigmoid"]["mean_cascade_minus_control_f1"], 3), rep_r2_iso=f(rh["R2"]["isotonic"]["mean_cascade_minus_control_f1"], 3), rep_tau=", ".join(f"{x:.2f}" for x in rh["R4"]["tau_sigmoid"]),
  rep_ok=[rh[k]["supported"] for k in ("R1", "R2", "R3", "R4")], rep_held="; ".join(f"seed {k}: {v.replace(';', ', ')}" for k, v in rh["held_out_types"].items()))
json.dump(N, open(OUT/"manuscript_numbers.json", "w"), indent=1, default=str); print("replication fields added", N["rep_ok"])

BE = pd.read_csv("results/cost_ratio/breakeven.csv"); CC = pd.read_csv("results/cost_ratio/component_costs.csv"); b200 = BE[BE.rf == "200 trees"].set_index("nn")
N.update(cr_be={k: f(100 * v, 0) for k, v in b200.breakeven_Rnn_batch.items()}, cr_single_range=f"{b200.single_ratio_nn_over_rf.min():.3f}–{b200.single_ratio_nn_over_rf.max():.3f}",
  cr_rf200_batch=f(CC[(CC.kind == "RF") & (CC.config == "200 trees")].batch_us_per_record.iloc[0], 1), cr_rf200_single=f(CC[(CC.kind == "RF") & (CC.config == "200 trees")].single_p50_ms.iloc[0], 1),
  cr_nn_big_single=f(CC[(CC.kind == "NN") & (CC.config == "2048x1024x512")].single_p50_ms.iloc[0], 2))
json.dump(N, open(OUT/"manuscript_numbers.json", "w"), indent=1, default=str); print("cost-ratio fields added")
