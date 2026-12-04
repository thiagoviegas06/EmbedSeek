"""Time the shared proxy's training and inference for the cost model (task C2).

Uses random unit vectors of the same shape as the real embeddings, so no data is needed.
Each step mirrors src/embedseek/proxy.py exactly:
- fit: class-weighted logistic regression on B labeled rows
- threshold: score the val split and pick the best-F1 threshold
- inference: score every row of the table (Jigsaw pool size), reported per 1,000 rows so N can scale

Labels come from a hidden linear direction (the top `pos_rate` of rows are positive), so the problem
is learnable like the real one. Two shares of positives are timed: 1% (like a random sample at low
prevalence) and 20% (like a warm-started sample). Each timing is the median of `REPEATS` runs.

Usage: python -I scripts/time_proxy.py
Writes results/proxy_costs.csv
"""
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from embedseek.proxy import best_f1_threshold

DIMS = [384, 768]                # MiniLM; mpnet and bge
BUDGETS = [100, 250, 500, 1000]  # labels B, as in every experiment
N_VAL = 15_929                   # Jigsaw val rows (threshold selection)
N_TABLE = 143_354                # Jigsaw pool rows: the table the proxy runs over
POS_RATES = [0.01, 0.2]          # share of positives in the labeled sample
REPEATS = 5


def cpu_name() -> str:
    """Chip name for the record (e.g. 'Apple M2' on a Mac)."""
    if platform.system() == "Darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if out.stdout.strip():
            return out.stdout.strip()
    return platform.processor() or platform.machine()


def unit_rows(rng, n, dim):
    x = rng.standard_normal((n, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def labels_for(x, w, pos_rate):
    s = x @ w
    return (s >= np.quantile(s, 1 - pos_rate)).astype(np.int8)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


rng = np.random.default_rng(0)
cpu = cpu_name()
rows = []
for dim in DIMS:
    w = rng.standard_normal(dim).astype(np.float32)
    X_val = unit_rows(rng, N_VAL, dim)
    y_val = labels_for(X_val, w, 0.01)  # val keeps a rare share, as in Jigsaw
    X_table = unit_rows(rng, N_TABLE, dim)

    for pos_rate, budget in [(p, b) for p in POS_RATES for b in BUDGETS]:
        fit_s, thr_s, inf_s = [], [], []
        for rep in range(REPEATS):
            X = unit_rows(rng, budget, dim)
            y = labels_for(X, w, pos_rate)
            clf = LogisticRegression(class_weight="balanced", max_iter=2000)
            _, t = timed(lambda: clf.fit(X, y))
            fit_s.append(t)
            _, t = timed(lambda: best_f1_threshold(y_val, clf.decision_function(X_val)))
            thr_s.append(t)
            _, t = timed(lambda: clf.decision_function(X_table))
            inf_s.append(t)

        infer = float(np.median(inf_s))
        rows.append({
            "dim": dim, "budget": budget, "pos_rate": pos_rate,
            "fit_secs": round(float(np.median(fit_s)), 4),
            "threshold_secs": round(float(np.median(thr_s)), 4),
            "infer_rows": N_TABLE, "infer_secs": round(infer, 4),
            "infer_ms_per_1k_rows": round(1e6 * infer / N_TABLE, 4),
            "repeats": REPEATS,
            "machine": f"{platform.system()} {platform.machine()}", "cpu": cpu, "cpu_count": os.cpu_count(),
            "python": platform.python_version(), "sklearn": sklearn.__version__,
        })
        print(rows[-1], flush=True)

out = Path("results") / "proxy_costs.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(f"\nwrote {out}")
