"""Timing/memory utilities (warm-up + repeats; medians)."""
from __future__ import annotations
import os, platform, resource, sys, time, tracemalloc
import numpy as np

def time_batch(fn, repeats: int = 5, warmup: int = 1) -> dict:
    for _ in range(warmup): fn()
    t = []
    for _ in range(repeats): s = time.perf_counter(); fn(); t.append(time.perf_counter() - s)
    return {"median_s": float(np.median(t)), "min_s": float(np.min(t)), "iqr_s": float(np.subtract(*np.percentile(t, [75, 25])))}

def single_record_latency(fn, X: np.ndarray, n: int = 300, seed: int = 0, warmup: int = 10) -> dict:
    """fn takes a (1,d) array. Per-record latency percentiles in ms (single-record, unbatched)."""
    idx = np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)
    for i in idx[:warmup]: fn(X[i:i + 1])
    t = []
    for i in idx: s = time.perf_counter(); fn(X[i:i + 1]); t.append((time.perf_counter() - s) * 1e3)
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)), "mean_ms": float(np.mean(t))}

def peak_python_memory_mb(fn) -> float:
    tracemalloc.start(); fn(); _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop(); return peak / 2**20

def environment_info() -> dict:
    import numpy, pandas, scipy, sklearn
    return {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(), "sklearn": sklearn.__version__,
            "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
