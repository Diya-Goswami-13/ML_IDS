"""Evaluation metrics. Positive class = malicious (1). Zero-denominator convention: ratio := 0.0 (documented, tested).
Averaging is always *binary on the positive class* unless stated."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def safe_div(num: float, den: float, zero: float = 0.0) -> float:
    return float(num / den) if den != 0 else float(zero)


def confusion_counts(y_true, y_pred) -> tuple[int, int, int, int]:
    """(TN, FP, FN, TP) for labels in {0,1}."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if y_true.shape != y_pred.shape: raise ValueError("y_true and y_pred must have the same shape")
    return (int(((y_true == 0) & (y_pred == 0)).sum()), int(((y_true == 0) & (y_pred == 1)).sum()),
            int(((y_true == 1) & (y_pred == 0)).sum()), int(((y_true == 1) & (y_pred == 1)).sum()))


def rates_from_counts(tn, fp, fn, tp) -> dict:
    prec, rec = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    return {"accuracy": safe_div(tp + tn, tp + tn + fp + fn), "precision": prec, "recall": rec,
            "f1": safe_div(2 * prec * rec, prec + rec), "fpr": safe_div(fp, fp + tn), "fnr": safe_div(fn, fn + tp)}


def compute_metrics(y_true, y_pred, score=None) -> dict:
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    out = rates_from_counts(tn, fp, fn, tp)
    out.update(tn=tn, fp=fp, fn=fn, tp=tp, n=tn + fp + fn + tp, prevalence=safe_div(tp + fn, tn + fp + fn + tp))
    yt = np.asarray(y_true)
    if score is not None and len(np.unique(yt)) == 2:
        out["roc_auc"], out["pr_auc"] = float(roc_auc_score(yt, score)), float(average_precision_score(yt, score))
    else: out["roc_auc"] = out["pr_auc"] = float("nan")
    return out


def wts(f1: float, fpr: float, recall: float, alpha: float = 0.5, beta: float = 0.3, gamma: float = 0.2) -> float:
    """Original Weighted Threat Score alpha*F1 - beta*FPR + gamma*Recall (weights >=0, sum 1). Reproduced as-is, not endorsed."""
    if min(alpha, beta, gamma) < 0 or abs(alpha + beta + gamma - 1.0) > 1e-9: raise ValueError("WTS weights must be non-negative and sum to 1")
    return alpha * f1 - beta * fpr + gamma * recall


def expected_cost(fpr: float, fnr: float, prevalence: float, c_fn: float = 10.0, c_fp: float = 1.0, nn_rate: float = 0.0, c_nn: float = 0.0) -> float:
    """Expected cost per record at *deployment* prevalence pi: pi*c_fn*FNR + (1-pi)*c_fp*FPR + c_nn*R_NN.
    FPR and FNR do not depend on test prevalence, so a benchmark result can be re-priced for a realistic base rate."""
    if not 0.0 <= prevalence <= 1.0: raise ValueError("prevalence must be in [0,1]")
    return prevalence * c_fn * fnr + (1 - prevalence) * c_fp * fpr + c_nn * nn_rate


def false_alerts_per_true_alert(fpr: float, recall: float, prevalence: float) -> float:
    return safe_div((1 - prevalence) * fpr, prevalence * recall, zero=float("inf"))


def brier_score(y_true, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y_true, float)) ** 2))


def expected_calibration_error(y_true, p, n_bins: int = 15) -> float:
    """Top-label ECE, equal-width bins on confidence max(p,1-p) over [0.5,1]; 15 bins (documented choice)."""
    y, p = np.asarray(y_true).astype(int), np.asarray(p, float)
    pred = (p >= 0.5).astype(int); conf = np.where(pred == 1, p, 1 - p); correct = (pred == y).astype(float)
    idx = np.clip(np.digitize(conf, np.linspace(0.5, 1.0, n_bins + 1)[1:-1]), 0, n_bins - 1); ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any(): ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)
