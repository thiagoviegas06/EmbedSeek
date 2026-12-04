"""Jigsaw cost table for the cost model (task C3; definition in docs/15_cost_model.md).

For each method x predicate x budget: mean F1 over the seeds, how often no proxy could be trained,
and the expected $ cost of one filter query over the Jigsaw pool, with embeddings cached and
computed on the fly, at every low / central / high price. Also the labels each method needs for its
mean F1 to reach 90% of the ceiling (the proxy trained on every pool label).

Reads results/: bandit_<proxy>.csv, warm_start_<proxy>.csv, embedding_costs.csv, proxy_costs.csv,
encoder_diagnostics.csv. Reads no data/ and no labels: only finished runs.

Usage: python -I scripts/cost_table.py bge-base-en-v1.5
Writes results/cost_table_jigsaw_<proxy>.csv and results/labels_to_target_jigsaw_<proxy>.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from embedseek.cost import P_GPU_HOUR, P_LABEL, labels_to_target, llm_only_cost, query_cost

ENCODERS = ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "bge-base-en-v1.5"]
TARGETS = [0.8, 0.9]  # shares of the ceiling F1; the strict fallback uses the last one
# (name, result file, sampler, variant, encoders it searches with); the proxy encoder is added below
METHODS = [
    ("Random", "bandit", "random", "-", []),
    ("Query search (bge)", "bandit", "query", "bge-base-en-v1.5", ["bge-base-en-v1.5"]),
    ("Warm start + LTS-lite (bge)", "bandit", "lts_lite", "bge-base-en-v1.5+warm", ["bge-base-en-v1.5"]),
    ("Two-level bandit + warm start", "bandit", "hier_lts", "share+warm", ENCODERS),
    ("Pooled warm start (5 sentences, 3 encoders) + LTS-lite (MiniLM)", "warm_start", "lts_minilm", "5s-3enc",
     ENCODERS),
]

proxy = sys.argv[1]
res = Path("results")

emb = pd.read_csv(res / "embedding_costs.csv")
emb = emb[emb.dataset == "jigsaw"].assign(slug=lambda d: d.model.str.split("/").str[-1])
pool = emb[emb.split == "pool"].set_index("slug")
secs_per_row = pool.seconds / pool.rows
n_rows = int(pool.rows.iloc[0])                                      # the table: Jigsaw pool
n_val = int(emb[(emb.split == "val") & (emb.slug == proxy)].rows.iloc[0])
dim = int(pool.loc[proxy, "dim"])

timing = pd.read_csv(res / "proxy_costs.csv")
timing = timing[timing.dim == dim]
train_secs = (timing.fit_secs + timing.threshold_secs).groupby(timing.budget).mean()  # mean over shares of positives
infer_secs_per_row = float((timing.infer_secs / timing.infer_rows).mean())

diag = pd.read_csv(res / "encoder_diagnostics.csv")
ceiling = (diag[(diag.kind == "ceiling") & (diag.metric == "f1") & (diag.model_a == proxy)]
           .drop_duplicates("label").set_index("label").value)

rows, targets = [], []
for name, file, sampler, variant, search in METHODS:
    runs = pd.read_csv(res / f"{file}_{proxy}.csv")
    runs = runs[(runs.sampler == sampler) & (runs.variant == variant)]
    used = sorted(set(search) | {proxy})
    for label, by_label in runs.groupby("label"):
        target_f1 = TARGETS[-1] * ceiling[label]
        stats = by_label.groupby("budget").agg(
            seeds=("seed", "nunique"), n_pos=("n_pos", "mean"), f1=("f1", "mean"), f1_sd=("f1", "std"),
            trained=("trained", "mean"), sample_secs=("sample_secs", "mean"))
        # strict: a run also falls back to the LLM if its F1 is under the target
        stats["fail_rate"] = 1 - stats.trained
        stats["fail_rate_strict"] = (by_label.assign(ok=by_label.trained & (by_label.f1 >= target_f1))
                                     .groupby("budget").ok.mean().rsub(1))

        for share in TARGETS:
            labels, note = labels_to_target(stats.index, stats.f1, share * ceiling[label])
            targets.append({"method": name, "label": label, "target_share": share,
                            "ceiling_f1": round(ceiling[label], 3), "target_f1": round(share * ceiling[label], 3),
                            "labels_to_target": round(labels, 0), "note": note,
                            "labels_usd_central": round(labels * P_LABEL["central"], 2)})

        for budget, s in stats.iterrows():
            for p_name, p_label in P_LABEL.items():
                for g_name, p_gpu in P_GPU_HOUR.items():
                    common = dict(embed_secs_per_row=float(secs_per_row[used].sum()), sample_secs=s.sample_secs,
                                  train_secs=float(train_secs[budget]), infer_secs_per_row=infer_secs_per_row)
                    cached = query_cost(n_rows, budget, p_label, p_gpu, fail_rate=s.fail_rate, cached=True, **common)
                    fly = query_cost(n_rows, budget, p_label, p_gpu, fail_rate=s.fail_rate, cached=False, **common)
                    strict = query_cost(n_rows, budget, p_label, p_gpu, fail_rate=s.fail_rate_strict, cached=True,
                                        **common)
                    llm = llm_only_cost(n_rows, p_label)
                    rows.append({
                        "method": name, "label": label, "budget": budget, "encoders": "+".join(used),
                        "seeds": s.seeds, "n_pos": s.n_pos, "f1": s.f1, "f1_sd": s.f1_sd,
                        "fail_rate": s.fail_rate, "fail_rate_strict": s.fail_rate_strict,
                        "price_label": p_name, "p_label": p_label, "price_gpu": g_name, "p_gpu_hour": p_gpu,
                        "n_rows": n_rows, **{k: v for k, v in fly.items() if k != "total_usd"},
                        "total_cached_usd": cached["total_usd"], "total_onthefly_usd": fly["total_usd"],
                        "llm_only_usd": llm,
                        "savings_cached": llm / cached["total_usd"], "savings_onthefly": llm / fly["total_usd"],
                        "savings_cached_strict": llm / strict["total_usd"],
                        # sensitivity: the LLM would also have to label the val split used for the threshold
                        "savings_cached_with_val": llm / (cached["total_usd"] + n_val * p_label),
                    })

table = pd.DataFrame(rows)
table.round(6).to_csv(res / f"cost_table_jigsaw_{proxy}.csv", index=False)
pd.DataFrame(targets).to_csv(res / f"labels_to_target_jigsaw_{proxy}.csv", index=False)

central = table[(table.price_label == "central") & (table.price_gpu == "central")]
print(f"Jigsaw pool N = {n_rows:,}; proxy {proxy}; $ {P_LABEL['central']} per label; "
      f"$ {P_GPU_HOUR['central']} per GPU-hour; LLM on every row = $ {llm_only_cost(n_rows, P_LABEL['central']):,.0f}\n")
print(central.set_index(["label", "method", "budget"])[
    ["f1", "fail_rate", "total_cached_usd", "total_onthefly_usd", "savings_cached", "savings_onthefly"]]
    .round(2).to_string())
print("\nLabels to reach 80% and 90% of the ceiling F1 (NaN with note >max: not reached by 1,000 labels):")
print(pd.DataFrame(targets).set_index(["label", "target_share", "method"])
      [["target_f1", "labels_to_target", "note", "labels_usd_central"]].to_string())
print(f"\nwrote {res / f'cost_table_jigsaw_{proxy}.csv'} and {res / f'labels_to_target_jigsaw_{proxy}.csv'}")
