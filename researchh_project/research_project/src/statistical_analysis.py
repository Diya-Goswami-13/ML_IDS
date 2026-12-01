"""Paired statistical comparisons on identical test examples."""
from __future__ import annotations
import numpy as np
from scipy.stats import binomtest
_M = {"f1": lambda tp, fp, fn, tn: 2 * tp / np.maximum(2 * tp + fp + fn, 1), "recall": lambda tp, fp, fn, tn: tp / np.maximum(tp + fn, 1),
      "fpr": lambda tp, fp, fn, tn: fp / np.maximum(fp + tn, 1), "accuracy": lambda tp, fp, fn, tn: (tp + tn) / (tp + fp + fn + tn)}

def _counts(y, p, idx):
    yt, pr = y[idx], p[idx]
    return ((yt == 1) & (pr == 1)).sum(1), ((yt == 0) & (pr == 1)).sum(1), ((yt == 1) & (pr == 0)).sum(1), ((yt == 0) & (pr == 0)).sum(1)

def paired_bootstrap(y, pred_a, pred_b, metric="f1", n_boot=1000, seed=0, chunk=100) -> dict:
    """Bootstrap of metric(A)-metric(B) over resampled rows (same rows for both). Mean and 95% percentile CI."""
    y, a, b = (np.asarray(v).astype(int) for v in (y, pred_a, pred_b)); rng = np.random.default_rng(seed); f = _M[metric]; d, va = [], []
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, len(y), (min(chunk, n_boot - s), len(y))); ma, mb = f(*_counts(y, a, idx)), f(*_counts(y, b, idx)); d.append(ma - mb); va.append(ma)
    d, va = np.concatenate(d), np.concatenate(va)
    return {"metric": metric, "diff_mean": float(d.mean()), "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
            "a_ci_low": float(np.percentile(va, 2.5)), "a_ci_high": float(np.percentile(va, 97.5))}

def mcnemar_exact(y, pred_a, pred_b) -> dict:
    """Exact binomial McNemar. a_only = A right & B wrong; b_only = A wrong & B right."""
    y = np.asarray(y).astype(int); ra, rb = np.asarray(pred_a).astype(int) == y, np.asarray(pred_b).astype(int) == y
    b, c = int((ra & ~rb).sum()), int((~ra & rb).sum())
    return {"a_only_correct": b, "b_only_correct": c, "p_value": 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)}

def holm(pvals) -> list[float]:
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order): run = max(run, (m - rank) * pvals[i]); adj[i] = min(1.0, run)
    return adj.tolist()
