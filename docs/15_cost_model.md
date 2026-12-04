# Cost model (Direction E): definition and assumptions

Tasks C1 and C2 in [docs/14](14_final_week_plan.md); brief in [TEAMMATES.md](../TEAMMATES.md) §5. Owner: Deep Paghdal. Status: equation, assumptions and proxy timings (Dec 3) and the Jigsaw cost table (§6, Dec 4) done; the plots and the Amazon break-even (C4) are next.

**Question:** a proxy exists to save money compared with asking the LLM about every row. For one filter query over a table of N rows, what does each sampling method cost in total, and when does the smarter sampler pay for itself?

## 1. The equation

Total cost of answering one filter query with a proxy, using method *m* and a budget of *B* labels:

```
C_m(N, B) = C_embed,m(N)          embed the N rows with every encoder the method uses (0 if cached)
          + B · p_label           the LLM labels the B sampled rows
          + C_sample,m(B)         the sampler's own compute (random ≈ 0)
          + C_train(B)            fit the logistic regression and pick its threshold on val
          + C_infer(N)            score the N rows with the proxy
          + f_m(B) · N · p_label  fallback: if no proxy could be trained, the LLM labels every row anyway
```

**The baseline to beat:** asking the LLM about every row, `C_LLM(N) = N · p_label`.

**Savings:** `C_LLM(N) / C_m(N, B)`. Above 1, the proxy pays for itself.

## 2. Every term

| Term | Meaning | How we get it | Source file |
|---|---|---|---|
| `C_embed,m(N)` | `N × Σ s_e × p_gpu` over every encoder *e* the method uses, to search or as the proxy embedding. The bge proxy embedding is always needed (below) | `s_e` = seconds per row on an A100, measured | `results/embedding_costs.csv` |
| `p_label` | Price of one LLM label | Assumption (§3) | — |
| `C_sample,m(B)` | Sampler compute: `sample_secs × p_cpu` | Measured on cluster CPUs, per run | `sample_secs` in `results/bandit_*.csv`, `results/warm_start_*.csv` |
| `C_train(B)` | `(fit_secs + threshold_secs) × p_cpu` | Measured on a laptop with random arrays of the real shape, at 1% and 20% positives | `results/proxy_costs.csv` (`scripts/time_proxy.py`) |
| `C_infer(N)` | `N × infer_ms_per_1k_rows / 10⁶ × p_cpu` | Same | `results/proxy_costs.csv` |
| `f_m(B)` | Chance the fallback is paid: share of the 10 seeds where no proxy could be trained (`trained == False`, i.e. the sample held no positive) | Measured | `trained` in the result CSVs |
| `p_cpu` | Price of one second of CPU compute | We charge CPU time at the GPU price (§3). This overestimates it on purpose; the terms stay tiny anyway | — |

**Encoders each method needs** (bge proxy):

| Method | Result rows | Encoders embedded |
|---|---|---|
| Random | `random` | bge |
| Query search on bge | `query`, `bge-base-en-v1.5` | bge |
| Warm start + LTS-lite on bge | `lts_lite`, `bge-base-en-v1.5+warm` | bge |
| Pooled warm start (5 sentences, 3 encoders) + LTS-lite on MiniLM | `lts_minilm`, `5s-3enc` (`warm_start_*.csv`) | MiniLM, mpnet, bge |
| Two-level bandit with warm start | `hier_lts`, `share+warm` | MiniLM, mpnet, bge |

## 3. Assumptions

| Parameter | Low | Central | High | Source |
|---|---|---|---|---|
| `p_label` ($ per LLM label) | 0.002 | **0.02** | 0.20 | LTS (Barbosa et al. 2025): about 2,000 GPT-4 calls for about $40 per task, so $0.02 per label ([notes](papers/02_barbosa2025_lts_wildlife.md)). Low and high are 10× either side, for cheaper models or longer prompts |
| `p_gpu` ($ per A100 GPU-hour) | 1.19 | **2.50** | 5.07 | On-demand A100 80GB prices range from $1.19 to $5.07 per GPU-hour across providers ([Beam, A100 pricing](https://www.beam.cloud/blog/nvidia-a100-80gb-pricing)) |
| `N` (rows in the table) | — | **143,354** (Jigsaw pool) | — | The table-size plot sweeps N from 10³ to 10⁸ |

## 4. Simplifications to state in the paper

- **No real LLM.** Human labels stand in for LLM labels, so label noise and LLM latency are not modeled.
- **Timings come from three machines:** an A100 for embedding, cluster CPUs for the sampler, and a laptop for the proxy (its chip is recorded in `results/proxy_costs.csv`). Compute turns out to be small next to labels, so this does not change the conclusions.
- **Synthetic arrays for the proxy timings.** Training and scoring time depend on the array shape, not on the text, so random unit vectors of the real dimension stand in for the embeddings. Two shares of positives are timed to check that class balance does not change the cost.
- **Cached vs on-the-fly embedding.** We report both: `C_embed = 0` when the embeddings already exist, and the measured cost when they must be computed. Chung et al. report that savings fall from over 100× to about 2.5× when embeddings are computed on the fly, so this term matters most for the methods that use three encoders.
- **Fallback = no proxy could be trained.** As a sensitivity check, we also count runs whose F1 is below 90% of the ceiling as failures.
- **The B labels are counted even when the fallback is paid.** They overlap with the N fallback labels, but B ≪ N.
- **Validation labels are left out.** The threshold is picked on a human-labeled val split that every method shares. A deployment would have to label it too; §6 shows what that does to the savings.

## 5. What this feeds

| Task | Output |
|---|---|
| C2 | `results/proxy_costs.csv`: training and inference timings |
| C3 | Jigsaw cost table per method × budget (F1, failure rate, expected cost, savings), and the labels each method needs to reach 80% and 90% of the ceiling F1. Also the sampler's overhead next to its label cost: the handout's "LTS-quality proxies at query-engine speed" question. Results in §6 |
| C4 | Plots: total cost vs table size N (break-even table size), and the break-even share of positives on Amazon |
| C5 | The paper's cost section and 2–3 slides |

**The question the encoder rows answer:** pooling three encoders in the warm start adds F1 on identity_hate ([docs/14](14_final_week_plan.md) §2) but needs MiniLM and mpnet embedded on top of bge. The cost table shows whether that gain is worth the extra embedding when embeddings are not cached.

## 6. Jigsaw results (C3)

**Reproduce:** `python -I scripts/cost_table.py bge-base-en-v1.5` writes
- `results/cost_table_jigsaw_bge-base-en-v1.5.csv`: every method × predicate × budget × price, with each cost term;
- `results/labels_to_target_jigsaw_bge-base-en-v1.5.csv`: labels needed to reach 80% and 90% of the ceiling F1.

**Setting:** one filter query over the Jigsaw pool (N = 143,354), bge proxy, central prices ($0.02 per label, $2.50 per GPU-hour). Asking the LLM about every row costs **$2,867**. F1 is the mean of 10 seeds (query search: one deterministic run). Costs assume cached embeddings; computing them on the fly adds $0.15 (bge only) or $0.34 (three encoders).

### At 100 labels

| Method | threat F1 | threat: runs with no proxy | threat cost (savings) | identity_hate F1 | identity_hate: runs with no proxy | identity_hate cost (savings) |
|---|---|---|---|---|---|---|
| Random | 0.04 | 8 of 10 | $2,296 (1.25×) | 0.14 | 4 of 10 | $1,149 (2.5×) |
| Query search (bge) | 0.11 | 0 | $2.00 (≈ 1,430×) | 0.27 | 0 | $2.00 (≈ 1,430×) |
| Warm start + LTS-lite (bge) | **0.41** | 0 | $2.00 (≈ 1,430×) | 0.33 | 0 | $2.00 (≈ 1,430×) |
| Two-level bandit + warm start | 0.41 | 0 | $2.00 (≈ 1,430×) | 0.33 | 0 | $2.00 (≈ 1,430×) |
| Pooled warm start (5 sentences, 3 encoders) + LTS-lite (MiniLM) | 0.39 | 0 | $2.00 (≈ 1,430×) | **0.36** | 0 | $2.00 (≈ 1,430×) |

**At 1,000 labels** every method trains a proxy in all 10 runs, so every method costs about $20 (≈ 143×). Mean F1:

| Method | threat | identity_hate |
|---|---|---|
| Random | 0.29 | 0.40 |
| Query search (bge) | 0.37 | 0.41 |
| Warm start + LTS-lite (bge) | **0.48** | 0.41 |
| Two-level bandit + warm start | 0.46 | 0.43 |
| Pooled warm start (5 sentences, 3 encoders) + LTS-lite (MiniLM) | 0.41 | **0.45** |

### Labels to reach a share of the ceiling F1

Ceiling = the bge proxy trained on every pool label: threat 0.48, identity_hate 0.52. Labels are interpolated linearly between the budgets 100, 250, 500 and 1,000; "> 1,000" means not reached.

| Method | threat 80% | threat 90% | identity_hate 80% | identity_hate 90% |
|---|---|---|---|---|
| Random | > 1,000 | > 1,000 | > 1,000 | > 1,000 |
| Query search (bge) | > 1,000 | > 1,000 | ≈ 1,000 | > 1,000 |
| Warm start + LTS-lite (bge) | ≤ 100 | **≈ 500** | ≈ 980 | > 1,000 |
| Two-level bandit + warm start | ≤ 100 | ≈ 510 | ≈ 840 | > 1,000 |
| Pooled warm start (5 sentences, 3 encoders) + LTS-lite (MiniLM) | ≤ 100 | > 1,000 | **≈ 630** | > 1,000 |

### Findings

1. **Labels are almost the whole bill.** Embedding, sampling, training and scoring add at most about $0.35 to a query (three encoders, embedded on the fly), next to $2–20 of labels. The costliest sampler run (warm start + LTS-lite on bge, 1,000 labels) uses about $0.015 of compute. That answers the handout's "LTS-quality proxies at query-engine speed" question: LTS retrains a BERT model every round, while ours fits a logistic regression in milliseconds.
2. **Savings ≈ N / (B + f · N),** where f is the share of runs that fall back to the LLM. Because labels dominate both sides, the ratio hardly depends on the price per label: with no failed runs, 100 labels save about 1,430× and 1,000 labels about 143×, at $0.002, $0.02 or $0.20 per label alike (cached). Only at $0.002 per label does on-the-fly embedding show: 813× instead of 1,433× at 100 labels with bge.
3. **Random sampling's failures are what cost money.** On threat at 100 labels, 8 of 10 random runs find no positive, so the query falls back to the LLM: an expected $2,296, a saving of only 1.25×. Every other method trains a proxy in all 10 runs at every budget.
4. **The same budget costs the same, so methods differ in quality per dollar.** On threat, warm start + LTS-lite reaches 90% of the ceiling with about 500 labels ($10); random does not get there within 1,000 ($20).
5. **Combining encoders pays for itself on identity_hate.** The pooled three-encoder warm start reaches 80% of the ceiling with about 630 labels, against about 980 for warm start + LTS-lite on bge: about 340 fewer labels ($6.90) for $0.19 more embedding on the fly. On threat it does not: it never reaches 90% within 1,000 labels. These are means; the confidence intervals for these comparisons are in [docs/14](14_final_week_plan.md) §2.

### Sensitivity (state these in the paper)

- **Strict fallback.** If a run whose F1 is under 90% of the ceiling also falls back to the LLM, most runs fall back at 100 labels (warm start + LTS-lite on bge: 7 of 10 on threat, all 10 on identity_hate). Only warm start + LTS-lite on bge for threat at 1,000 labels clears the bar in all 10 runs. Our budgets buy a usable proxy, not a near-ceiling one.
- **Validation labels.** The threshold is picked on a 15,929-row human-labeled val split. If the LLM had to label it too, every method would pay $319 more and the savings would fall to about 8.5–9× (cached, central prices). The ranking of methods stays the same, but the headline savings depend on this. Picking the threshold with fewer labels is future work.
