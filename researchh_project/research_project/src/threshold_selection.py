"""Validation-only routing-threshold selection."""
from __future__ import annotations
import numpy as np, pandas as pd
from .cascade import assemble
from .metrics import compute_metrics

def tau_grid(conf, n: int = 201) -> np.ndarray:
    return np.unique(np.concatenate([[0.5], np.quantile(conf, np.linspace(0, 1, n)), [1.0 + 1e-9]]))

def sweep(conf, rf_label, nn_label, y, taus) -> pd.DataFrame:
    rows = []
    for t in taus:
        pred, routed = assemble(conf, rf_label, nn_label, t); m = compute_metrics(y, pred); m.update(tau=float(t), r_nn=float(routed.mean())); rows.append(m)
    return pd.DataFrame(rows)

def select_threshold(val_sweep: pd.DataFrame, ref: dict, delta_recall: float = 0.005, delta_fpr: float = 0.005) -> dict:
    """Minimise R_NN s.t. recall >= recall(always-NN)-delta_recall and FPR <= FPR(always-NN)+delta_fpr (validation only).
    Ties broken by higher validation F1. Always-NN satisfies the constraints by construction."""
    ok = val_sweep[(val_sweep.recall >= ref["recall"] - delta_recall) & (val_sweep.fpr <= ref["fpr"] + delta_fpr)]
    if ok.empty: return {"tau": 1.0 + 1e-9, "r_nn": 1.0, "feasible": False}
    b = ok.sort_values(["r_nn", "f1"], ascending=[True, False]).iloc[0]
    return {"tau": float(b.tau), "r_nn": float(b.r_nn), "feasible": True}
