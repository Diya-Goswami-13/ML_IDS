"""Figures generated exclusively from result files (CSV/NPZ). Run: python scripts/make_figures.py results/<run> paper/figures"""
from __future__ import annotations
import pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300})
LABEL = {"mlp": "NN", "rf": "RF", "hgb": "HGB", "et": "ExtraTrees", "dt": "DT", "svm": "SVM*", "knn": "kNN", "lr": "LogReg", "nb": "NaiveBayes", "dummy": "Dummy",
         "Cascade[none,orig]": "Cascade (orig, τ=0.75)", "Cascade[none,valsel]": "Cascade (raw, val-sel)", "Cascade[sigmoid,valsel]": "Cascade (sigmoid, val-sel)", "Cascade[isotonic,valsel]": "Cascade (isotonic, val-sel)"}

def fig_model_comparison(run: pathlib.Path, out: pathlib.Path):
    S = pd.read_csv(run / "summary.csv"); fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, sp, t in zip(axes, ("iid_test", "test"), ("iid hold-out (KDDTrain+ 20%)", "shifted KDDTest+")):
        d = S[(S.split == sp) & (S.model != "dummy")].sort_values("f1_mean"); y = np.arange(len(d))
        ax.barh(y, d.f1_mean, xerr=d.f1_sd.fillna(0), color=["#c0504d" if m.startswith("Cascade") else "#4f81bd" for m in d.model], capsize=2)
        ax.set_yticks(y); ax.set_yticklabels([LABEL.get(m, m) for m in d.model]); ax.set_xlabel("F1 (attack = positive)"); ax.set_title(t, fontsize=8)
        ax.set_xlim(0.2 if sp == "test" else 0.95, 1.0 if sp == "iid_test" else 0.9)
    fig.tight_layout(); fig.savefig(out / "fig_model_comparison.png"); plt.close(fig)

def fig_threshold_sweep(run: pathlib.Path, out: pathlib.Path):
    S = pd.read_csv(run / "threshold_sweep.csv"); S = S[(S.variant == "corr") & (S.seed == 0)]; fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for cal, col in zip(("none", "sigmoid", "isotonic"), ("#4f81bd", "#9bbb59", "#c0504d")):
        d = S[(S.split == "test") & (S.calibrator == cal)]; axes[0].plot(d.r_nn, d.f1, label=cal, color=col); axes[1].plot(d.r_nn, d.recall, color=col); axes[2].plot(d.r_nn, d.fpr, color=col)
    v = S[(S.split == "val") & (S.calibrator == "none")]; axes[0].plot(v.r_nn, v.f1, "k--", lw=0.8, label="val (iid), raw")
    for a, t in zip(axes, ("F1", "Recall", "FPR")): a.set_xlabel("NN routing rate $R_{NN}$"); a.set_title(f"{t} on KDDTest+ (post-hoc, descriptive)" if t == "F1" else t, fontsize=7)
    axes[0].legend(fontsize=6, title="calibration", title_fontsize=6); fig.tight_layout(); fig.savefig(out / "fig_threshold_sweep.png"); plt.close(fig)

def fig_reliability(run: pathlib.Path, out: pathlib.Path, bins: int = 10):
    z = np.load(run / "predictions_seed0.npz", allow_pickle=True); fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.6), sharey=True)
    for ax, sp, t in zip(axes, ("iid_test", "test"), ("iid hold-out", "shifted KDDTest+")):
        y = z[f"y|{sp}"]
        for key, lab in ((f"p_rf_raw|{sp}", "RF raw"), (f"p_nn|{sp}", "NN")):
            p = z[key]; idx = np.clip((p * bins).astype(int), 0, bins - 1); xs = [p[idx == b].mean() for b in range(bins) if (idx == b).sum() > 20]; ys = [y[idx == b].mean() for b in range(bins) if (idx == b).sum() > 20]
            ax.plot(xs, ys, "o-", ms=3, label=lab)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8); ax.set_title(t, fontsize=8); ax.set_xlabel("predicted P(attack)")
    axes[0].set_ylabel("observed attack fraction"); axes[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(out / "fig_reliability.png"); plt.close(fig)

def fig_efficiency(run: pathlib.Path, out: pathlib.Path):
    E = pd.read_csv(run / "efficiency.csv"); E = E[E.component != "preprocessing"]; fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6)); x = np.arange(len(E))
    for ax, col, t in zip(axes, ("batch_us_per_record", "single_p50_ms"), ("batch inference (µs / record)", "single-record latency, median (ms)")):
        ax.bar(x, E[col], color=["#c0504d" if c.startswith("Cascade") else "#4f81bd" for c in E.component]); ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(E.component, rotation=40, ha="right", fontsize=6); ax.set_title(t, fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig_efficiency.png"); plt.close(fig)

def fig_family_recall(run: pathlib.Path, out: pathlib.Path):
    F = pd.read_csv(run / "per_family.csv"); F = F[F.split == "test"].groupby("model").mean(numeric_only=True)
    cols = ["normal_specificity", "DoS_recall", "Probe_recall", "R2L_recall", "U2R_recall", "seen_attack_types_recall", "unseen_attack_types_recall"]
    rows = [m for m in ("rf", "hgb", "mlp", "svm", "dt", "Cascade[none,orig]", "Cascade[sigmoid,valsel]") if m in F.index]; d = F.loc[rows, cols]
    fig, ax = plt.subplots(figsize=(5.6, 2.8)); im = ax.imshow(d.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace("_recall", "").replace("_specificity", " (spec.)").replace("_", " ") for c in cols], rotation=35, ha="right", fontsize=6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([LABEL.get(r, r) for r in rows], fontsize=6)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]): ax.text(j, i, f"{d.iat[i, j]:.2f}", ha="center", va="center", color="w" if d.iat[i, j] < 0.6 else "k", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03); fig.tight_layout(); fig.savefig(out / "fig_family_recall.png"); plt.close(fig)

def make_all(run, out):
    run, out = pathlib.Path(run), pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    for f in (fig_model_comparison, fig_threshold_sweep, fig_reliability, fig_efficiency, fig_family_recall): f(run, out)
