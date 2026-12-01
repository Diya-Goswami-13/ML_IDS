"""Per-family analysis helpers."""
from __future__ import annotations
import numpy as np, pandas as pd

def family_recall(families, seen_mask, y_pred) -> dict:
    """Recall per attack family, specificity on 'normal', and recall on attack types seen / unseen in training."""
    fam, pred, out = np.asarray(families), np.asarray(y_pred).astype(int), {}
    for f in np.unique(fam):
        m = fam == f; out[f"{f}_specificity" if f == "normal" else f"{f}_recall"] = float((pred[m] == (0 if f == "normal" else 1)).mean()); out[f"{f}_n"] = int(m.sum())
    if seen_mask is not None:
        atk = fam != "normal"
        for tag, m in (("seen_attack_types", atk & seen_mask), ("unseen_attack_types", atk & ~seen_mask)):
            out[f"{tag}_recall"] = float(pred[m].mean()) if m.any() else float("nan"); out[f"{tag}_n"] = int(m.sum())
    return out

def f1_vs_rnn_area(sweep_df: pd.DataFrame) -> float:
    """Area under F1 as a function of NN routing rate over R_NN in [0,1] (higher = better trade-off)."""
    d = sweep_df.groupby("r_nn", as_index=False)["f1"].max().sort_values("r_nn"); x, y = d.r_nn.to_numpy(), d.f1.to_numpy()
    if x[0] > 0: x, y = np.r_[0.0, x], np.r_[y[0], y]
    if x[-1] < 1: x, y = np.r_[x, 1.0], np.r_[y, y[-1]]
    return float(np.trapezoid(y, x))
