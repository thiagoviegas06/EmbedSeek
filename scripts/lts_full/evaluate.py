"""Evaluate the full-LTS runs (scripts/lts_full/run_lts.py): plain LTS vs LTS + our warm start, on Jigsaw.

Runs in OUR environment. For every run directory <runs>/<label>_<arm>_s<seed> and each evaluated round
(5 = 1,000 labels, 10 = 2,000 labels), two models are scored on the full test split:
- bert:  LTS's own model, the best fine-tuned BERT so far, at its argmax decision (p >= 0.5);
- proxy: our pipeline on the rows LTS chose: logistic regression on bge embeddings of the labeled rows,
         threshold picked on the full val split. This isolates the sampling: same proxy as every other
         EmbedSeek result, different rows.

Writes
- results/lts_full_runs_bge-base-en-v1.5.csv   one row per run x round x model: labels, positives, test F1, AP
- results/lts_full_pairs_bge-base-en-v1.5.csv  warm - plain, mean over seeds, with a 95% CI over test rows x
                                                seeds (mean_diff_ci, as in every other EmbedSeek comparison)
and prints both as tables.

Usage: python -I scripts/lts_full/evaluate.py [runs_dir]   (default /scratch/$USER/lts_full/runs)
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from embedseek.data import load_split
from embedseek.proxy import bootstrap_samples, mean_diff_ci, train_and_evaluate

DATA, MAIN = Path("data/jigsaw"), "bge-base-en-v1.5"
ROUNDS = {5: 1000, 10: 2000}
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(f"/scratch/{os.environ['USER']}/lts_full/runs")
OUT = Path("results")

pool, val, test = (load_split(DATA, s, MAIN) for s in ("pool", "val", "test"))

rows, boot = [], {}            # boot[(label, arm, round, model)] = list of per-seed F1 bootstrap arrays
for run in sorted(RUNS.iterdir()):
    m = re.fullmatch(r"(\w+?)_(plain|warm)_s(\d+)", run.name)
    if not m or not (run / "rounds.csv").exists():
        continue
    label, arm, seed = m.group(1), m.group(2), int(m.group(3))
    log = pd.read_csv(run / "rounds.csv").set_index("round")
    y_pool, y_val, y_test = pool.y(label), val.y(label), test.y(label)
    for rnd, budget in ROUNDS.items():
        if not (run / f"selected_round{rnd}.npy").exists() or rnd not in log.index:
            print(f"{run.name}: round {rnd} missing (run unfinished?)")
            continue
        ids = np.load(run / f"selected_round{rnd}.npy")
        n_pos = int(y_pool[ids].sum())
        res = train_and_evaluate(pool.emb[ids], y_pool[ids], val.emb, y_val, test.emb, y_test)
        probs = np.load(run / f"test_probs_round{rnd}.npy")
        models = {
            "proxy": (res.test_scores, res.threshold, res.f1, res.avg_precision),
            "bert": (probs, 0.5, float(log.loc[rnd, "test_f1"]), float(log.loc[rnd, "test_ap"])),
        }
        for model, (scores, thr, f1, ap) in models.items():
            rows.append({"label": label, "arm": arm, "seed": seed, "round": rnd, "labels": len(ids),
                         "positives": n_pos, "model": model, "test_f1": f1, "test_ap": ap,
                         "bert_improved_rounds": int(log.loc[:rnd, "improved"].sum())})
            f1s, _ = bootstrap_samples(y_test, scores, thr)
            boot.setdefault((label, arm, rnd, model), []).append(f1s)

runs = pd.DataFrame(rows)
if runs.empty:
    sys.exit(f"no finished runs under {RUNS}")
runs.to_csv(OUT / f"lts_full_runs_{MAIN}.csv", index=False)

pairs = []
for (label, rnd, model), g in runs.groupby(["label", "round", "model"]):
    a, b = boot.get((label, "warm", rnd, model)), boot.get((label, "plain", rnd, model))
    if not a or not b:
        continue
    lo, hi = mean_diff_ci(np.array(a), np.array(b))
    mean = g.groupby("arm")[["test_f1", "positives"]].mean()
    pairs.append({"label": label, "labels": ROUNDS[rnd], "model": model,
                  "seeds_warm": len(a), "seeds_plain": len(b),
                  "f1_warm": mean.loc["warm", "test_f1"], "f1_plain": mean.loc["plain", "test_f1"],
                  "f1_diff": mean.loc["warm", "test_f1"] - mean.loc["plain", "test_f1"],
                  "f1_diff_lo": lo, "f1_diff_hi": hi, "significant": lo > 0 or hi < 0,
                  "pos_warm": mean.loc["warm", "positives"], "pos_plain": mean.loc["plain", "positives"]})
pairs = pd.DataFrame(pairs)
pairs.to_csv(OUT / f"lts_full_pairs_{MAIN}.csv", index=False)

pd.set_option("display.width", 160)
print(runs.groupby(["label", "round", "model", "arm"])[["positives", "test_f1", "test_ap", "bert_improved_rounds"]]
      .agg(["mean", "min", "max"]).round(3))
print()
print(pairs.round(3).to_string(index=False))
print(f"wrote {OUT}/lts_full_runs_{MAIN}.csv and lts_full_pairs_{MAIN}.csv")
