"""Results tables for the new datasets (also feeds the cost model's break-even share).

Reads every results/new_<tag>_bge-base-en-v1.5.csv and its _pairs_ file written by run_new_datasets.py.
Reads no data/ and no labels: only finished runs.

Writes:
- results/new_summary_bge-base-en-v1.5.csv     mean over seeds per dataset x label x budget x method
- results/new_key_pairs_bge-base-en-v1.5.csv   the paired comparisons the paper reports (95% CIs)
- results/new_labels_to_target_bge-base-en-v1.5.csv  labels each method needs for mean F1 to reach 80% / 90%
  of the ceiling, per dataset (the share-of-positives axis for C4)
and prints them as markdown tables.

Usage: python -I scripts/summarize_new_datasets.py [results_dir]   (default results/; e.g. results/sentences_claude)
"""
import sys
from pathlib import Path

import pandas as pd

from embedseek.cost import labels_to_target

MODEL = "bge-base-en-v1.5"
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
METHODS = {   # (sampler, variant) -> short name used in the paper
    ("random", "-"): "random",
    ("query", "1s"): "query 1s",
    ("query", "5s"): "query 5s",
    ("lts", "cold"): "LTS cold",
    ("lts", "1s-1enc"): "warm 1s + LTS",
    ("lts", "5s-1enc"): "warm 5s + LTS",
    ("warm_random", "1s-1enc"): "warm 1s + random",
    ("warm_random", "5s-1enc"): "warm 5s + random",
    ("lts", "1s-3enc"): "warm 1s×3enc + LTS",
    ("lts", "5s-3enc"): "warm 5s×3enc + LTS",
}
KEY_PAIRS = [   # (A, B, the question it answers)
    ("lts/1s-1enc", "random/-", "warm start + LTS vs random"),
    ("lts/5s-1enc", "random/-", "varied warm start + LTS vs random"),
    ("lts/1s-1enc", "lts/cold", "warm vs cold LTS"),
    ("lts/5s-1enc", "lts/1s-1enc", "5 sentences vs 1"),
    ("lts/1s-1enc", "warm_random/1s-1enc", "LTS vs random after the warm start"),
    ("lts/5s-1enc", "query/5s", "LTS vs pure query search"),
    ("lts/5s-3enc", "lts/5s-1enc", "combine 3 encoders vs bge only"),
]
TARGETS = [0.8, 0.9]


def level_order(tag: str) -> tuple:
    """Amazon levels by share of positives, high to low; other datasets first."""
    if "_pct" in tag:
        return (1, -float(tag.split("_pct")[1]))
    return (0, 0.0)


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


runs = pd.concat([pd.read_csv(p) for p in sorted(RES.glob(f"new_*_{MODEL}.csv")) if "_pairs_" not in p.name],
                 ignore_index=True)
pairs = pd.concat([pd.read_csv(p) for p in sorted(RES.glob(f"new_*_pairs_{MODEL}.csv"))], ignore_index=True)
datasets = sorted(runs.dataset.unique(), key=level_order)

ceiling = runs[runs.sampler == "ceiling"].set_index(["dataset", "label"]).f1
runs = runs[runs.sampler != "ceiling"]
runs["method"] = [METHODS.get((s, v), f"{s}/{v}") for s, v in zip(runs.sampler, runs.variant)]
summary = (runs.groupby(["dataset", "label", "budget", "method"], sort=False)
               .agg(pool_share=("pool_share", "first"), seeds=("seed", "nunique"), n_pos=("n_pos", "mean"),
                    trained=("trained", "mean"), f1=("f1", "mean"), f1_sd=("f1", "std"),
                    ap=("avg_precision", "mean"), sample_secs=("sample_secs", "mean"),
                    proxy_secs=("proxy_secs", "mean"), pos_spread=("pos_spread", "mean"))
               .reset_index())
summary["ceiling_f1"] = [ceiling[d, l] for d, l in zip(summary.dataset, summary.label)]
summary.round(4).to_csv(RES / f"new_summary_{MODEL}.csv", index=False)

key = []
for a, b, question in KEY_PAIRS:
    sel = pairs[((pairs.method_a == a) & (pairs.method_b == b)) | ((pairs.method_a == b) & (pairs.method_b == a))]
    for r in sel.itertuples():
        sign = 1 if r.method_a == a else -1
        lo, hi = sorted([sign * r.f1_diff_lo, sign * r.f1_diff_hi])
        key.append({"dataset": r.dataset, "label": r.label, "budget": r.budget, "question": question,
                    "a": a, "b": b, "f1_diff": sign * r.f1_diff, "f1_diff_lo": lo, "f1_diff_hi": hi,
                    "significant": lo > 0 or hi < 0})
key = pd.DataFrame(key)
key.round(4).to_csv(RES / f"new_key_pairs_{MODEL}.csv", index=False)

targets = []
for (dataset, label, method), g in summary.groupby(["dataset", "label", "method"]):
    for share in TARGETS:
        labels, note = labels_to_target(g.budget, g.f1, share * ceiling[dataset, label])
        targets.append({"dataset": dataset, "label": label, "pool_share": g.pool_share.iloc[0], "method": method,
                        "target_share": share, "ceiling_f1": round(ceiling[dataset, label], 3),
                        "labels_to_target": labels, "note": note})
targets = pd.DataFrame(targets)
targets.to_csv(RES / f"new_labels_to_target_{MODEL}.csv", index=False)

# ---- markdown tables -----------------------------------------------------------------------------
show = [m for m in METHODS.values() if m in set(summary.method)]
for d in datasets:
    for label in sorted(summary[summary.dataset == d].label.unique()):
        s = summary[(summary.dataset == d) & (summary.label == label)]
        t = s.pivot(index="budget", columns="method", values="f1")[show].round(2).reset_index().astype({"budget": int})
        print(f"\n#### {d} / {label} (pool share {s.pool_share.iloc[0]:.4f}, ceiling F1 "
              f"{ceiling[d, label]:.2f}): mean test F1 over seeds\n")
        print(md(t))

print("\n#### Key paired differences in F1 (A − B, 95% CI; * = CI excludes 0)\n")
k = key.assign(cell=[f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if s else ''}"
                     for x, lo, hi, s in zip(key.f1_diff, key.f1_diff_lo, key.f1_diff_hi, key.significant)])
k["where"] = k.dataset + " / " + k.label
for q in [q for _, _, q in KEY_PAIRS if q in set(k.question)]:
    print(f"\n**{q}**\n")
    print(md(k[k.question == q].pivot(index="where", columns="budget", values="cell")
             .reindex(sorted(k[k.question == q]["where"].unique(), key=lambda w: level_order(w.split(" / ")[0])))
             .reset_index()))

print("\n#### Labels to reach 90% of the ceiling F1 (> 1000: not reached)\n")
t9 = targets[targets.target_share == 0.9].copy()
t9["cell"] = [("> 1000" if n == ">max" else f"{v:.0f}" + (" (≤)" if n == "<=min" else ""))
              for v, n in zip(t9.labels_to_target, t9.note)]
t9["where"] = t9.dataset + " / " + t9.label
print(md(t9.pivot(index="where", columns="method", values="cell")[show]
         .reindex(sorted(t9["where"].unique(), key=lambda w: level_order(w.split(" / ")[0]))).reset_index()))
print(f"\nwrote {RES}/new_summary_{MODEL}.csv, new_key_pairs_{MODEL}.csv, new_labels_to_target_{MODEL}.csv")
