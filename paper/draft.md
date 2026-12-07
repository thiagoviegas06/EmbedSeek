# Finding Needles Cheaply: Query-Seeded Sampling for Proxy Models over Rare Semantic Filters

**Team EmbedSeek:** Thiago Viegas, Deep Paghdal, Prashanth Sreenivasan
**Draft of 2026-12-07** (task P5). Final version due Dec 10.

> **Status of this draft.**
> - Written now: abstract, §1 intro, §2 related work, §3 setup, §4 method, §5 Jigsaw results (RQ1–RQ3), §8 limitations, §9 conclusion.
> - **Thiago:** §6, the new-dataset results (Amazon Polarity, Banking77), after R7.
> - **Deep:** §7, the cost section. A starting version built from docs/15 §6 is in place; replace or tighten it, and add C4 (break-even share of positives) when the Amazon runs land.
> - `[TODO: …]` marks a number, citation or figure that still has to be checked or filled in.
> - **Format, page limit and talk length are still unconfirmed** (docs/14 §6). Written in Markdown so it can be moved into the course template.

## Abstract

Databases now let users filter rows with natural-language predicates evaluated by a large language model (LLM), for example `AI.IF('this comment contains a threat', comment)`. Calling the LLM on every row is expensive, so a common shortcut labels a small random sample with the LLM, trains a cheap logistic-regression proxy on sentence embeddings, and runs the proxy over the table. That shortcut breaks when matching rows are rare: at 0.3% positives, 100 random labels usually contain no positive at all, and no proxy can be trained. We study **how to choose which rows to label** so that the proxy sees enough positives, and varied enough ones.

On Jigsaw Toxic Comments (threat, 0.30%; identity hate, 0.88%), we compare random sampling, query search, a cluster bandit in the style of LTS, and a two-level bandit that also chooses among three embedding models, all feeding the same fixed proxy and scored on human labels with paired confidence intervals over 10 seeds. Three findings stand out.
1. **A query-seeded warm start is the largest effect.** Labeling the 75 rows most similar to one example sentence before handing over to the bandit raises threat F1 at 100 labels from 0.03 to 0.41, against a ceiling of 0.48 with all 143K pool labels. Random sampling reaches only 0.29 with 1,000 labels.
2. **Choosing an embedding model online does not help.** A Thompson-sampling bandit over encoders ties the best single encoder once both get the same warm start. A reward that counts positives cannot see which encoder gives the better proxy.
3. **Combining encoders can help.** Pooling a warm start over three encoders and five example sentences adds 0.04–0.08 F1 on identity hate at 100–500 labels, where the encoders retrieve different positives.

Labels dominate the total cost: every sampler costs cents of compute against dollars of labels, so the smarter samplers buy proxy quality almost for free. `[TODO Thiago: one sentence on whether the findings hold on Amazon Polarity and Banking77.]`

## 1. Introduction

**Semantic filters are expensive.** Query engines increasingly expose LLM predicates as SQL functions such as `AI.IF`. Evaluated row by row, a filter over a table of N rows costs N LLM calls. At $0.02 per call, one filter over Jigsaw's 143K-comment pool costs about $2,900, and each new predicate costs the same again.

**Proxy models cut that cost, when positives are common.** Chung et al. [1] label a small uniform sample with the LLM, train a logistic regression on precomputed text embeddings, and score the whole table with it. They report over 100× savings with little loss in quality on balanced benchmarks.

**The shortcut fails for needles.** Many useful predicates match a small fraction of rows: threats, hate speech, fraud, a rare customer intent. With 0.3% positives, a uniform sample of 100 rows contains 0.3 positives in expectation. In our runs, 8 of 10 random samples of 100 Jigsaw comments contain no threat at all. No proxy can be trained, and the query falls back to the LLM on every row. Reweighting cannot recover positives that were never sampled.

**Adaptive sampling finds positives, at a price.** LTS [2] runs Thompson sampling over clusters of the data to find rare positives, retraining a BERT classifier each round. SEALS [5] and AnchorAL [4] search near labeled positives. All of them assume either a starting set of known positives or a prevalence high enough for a random first round to hit one.

**Our question** is Direction B of the course project: *how cheaply can we find enough, and varied enough, positives for the proxy?* We originally hypothesised that the **embedding model itself** is the lever: different pretrained encoders rank the same rows differently, so a bandit that learns which encoder is most productive for a predicate should find more varied positives than any single encoder. We tested that hypothesis directly and it did not hold. What did work was simpler.

**Contributions:**
1. **A controlled benchmark** for rare-positive sampling in front of a fixed proxy: frozen splits, an oracle that reveals a label only when a sampler asks for it, a proxy that is identical for every method, and paired bootstrap confidence intervals over test rows and 10 sampler seeds.
2. **Evidence that a query-seeded warm start is what makes LTS-style sampling work at very low prevalence** with a cheap logistic-regression proxy, and that writing the query as an *example row* rather than a description of the predicate matters (22× more threats retrieved with a symmetric encoder).
3. **A controlled negative result:** a bandit that chooses among embedding models online does not beat the best fixed encoder once the warm start is in place. We trace this to the reward, which counts positives while proxy quality follows their variety.
4. **Combine, don't choose:** pooling several encoders and several example sentences in the warm start helps where the encoders disagree.
5. **A cost model** showing that labels are nearly the whole bill, so the smarter samplers cost almost nothing extra (§7, Deep).
`[TODO Thiago: a contribution bullet for the Amazon / Banking77 results if they support the claims.]`

## 2. Related work

**Proxy models for LLM queries.** Chung et al. [1] study `AI.IF`-style predicates and replace most LLM calls with a logistic regression on text embeddings trained from a small LLM-labeled sample. They report >100× cost and latency reduction when embeddings are precomputed, falling to about 2.5× when embeddings must be computed on the fly. They sample uniformly and note that top-K sampling by query relevance can give a *more* imbalanced sample than random. Our pipeline is theirs, with only the sampling step changed.

**Adaptive sampling for rare positives.** LTS [2] (Barbosa et al.) finds wildlife-trafficking ads by Thompson sampling over topic clusters, rewarding a cluster when retraining on its batch improves validation F1, and fine-tuning BERT each round. Its first round picks a cluster at random, which works at its prevalence but not at ours, and its keyword-search baseline shows the high-precision, low-recall pattern we also see for pure query search. We implement a lighter version (LTS-lite: k-means clusters, a logistic regression, a "batch found a positive" reward) and add a warm start in front of it.

**Search around known positives.** SEALS [5] restricts active-learning candidates to nearest neighbours of labeled rows, starting from a seed of 5 known positives. AnchorAL [4] retrieves neighbours of diverse labeled anchors to avoid the "missed cluster effect", where seed positives from one region keep the search there. Both assume the seed positives are given. Our warm start has to find them from a query, and our varied example sentences target the same missed-cluster problem.

**Search instead of, or before, active learning.** Attenberg and Provost [6] argue that under extreme class imbalance it is better to have humans *search* for rare-class examples ("guided learning") than to rely on active learning alone. Our warm start is an automatic version of that idea. `[TODO: read [6] before final submission and check this summary; docs/12 §6 flags it as unread.]`

**Embedding choice.** Sentence encoders differ in training objective: all-MiniLM-L6-v2 and all-mpnet-base-v2 are trained for symmetric similarity, bge-base-en-v1.5 for retrieval. Chung et al. [1] show that proxy F1 varies across encoders. To our knowledge, varying the *sampler's* embedding adaptively has not been studied; we test it and report a negative result.

**Where our contribution sits.** Seeding a learner with search results is established practice, and the course handout lists "seeding the search with the embedding of the query prompt" as an idea to try. Our contribution is the controlled evidence: how large the effect is at 0.3–0.9% prevalence, what it depends on (the wording of the query, the number of sentences and encoders), and the negative result for choosing encoders online.

## 3. Problem setup

### 3.1 The pipeline

```
1. Embed every row ─► 2. SAMPLE B rows ─► 3. LLM labels them ─► 4. Train the proxy ─► 5. Score every row
                      └── the only step we vary
```

- **Rows and predicate.** A table of N text rows and a yes/no predicate, such as "is this comment a threat?".
- **Budget.** The sampler may request B labels, B ∈ {100, 250, 500, 1,000}.
- **Oracle.** We simulate the LLM with the dataset's human labels. A sampler sees a row's label only after requesting it, and every sampler is tested for this with a "spy" oracle that records each request. We have not run a real LLM labeler (§8).
- **Proxy (fixed for every method).** Logistic regression with balanced class weights on one reference embedding (bge-base-en-v1.5 unless stated otherwise; all-MiniLM-L6-v2 as a robustness check). Its decision threshold maximises F1 on a held-out validation split. A sample with no positive cannot train a proxy; we record that run as F1 = 0 rather than dropping it.

Keeping the proxy fixed means every difference in F1 comes from *which rows were labeled*, not from classifier capacity.

### 3.2 Metrics

- **Positives found** among the B labels.
- **Test F1** of the proxy on a held-out, human-labeled test split at natural prevalence; also precision, recall and average precision (AP), which does not depend on the threshold.
- **Uncertainty.** Every stochastic sampler runs 10 seeds. To compare methods A and B we use a **paired bootstrap**: resample the test rows (1,000 times) and the seeds together, recompute mean F1 for both methods on the same resample, and report the 95% interval of the difference. A difference is significant when the interval excludes 0. Pairing cancels test-set noise that both methods share, which matters with only 211 test threats.
- **Ceiling.** The proxy trained on *every* pool label: the best this proxy and embedding can do.

### 3.3 Datasets

| Dataset | Role | Predicate(s) | Pool / val / test | Positives |
|---|---|---|---|---|
| **Jigsaw Toxic Comments** (Wikipedia talk pages) | Naturally rare classes | threat; identity_hate | 143,354 / 15,929 / 63,939 | 0.30% (427 in pool); 0.88% (1,257) |
| **Amazon Polarity** (MTEB) | Reproduces Chung et al.; controlled share of positives | the review is negative | pct50: 199,997 / 60,000 / 139,999 | 50, 20, 5, 1, 0.5, 0.1% |
| **Banking77** (MTEB) | Nuanced predicates with close sibling intents | 4 intents, one vs rest | 7,836 / 1,960 / 3,266 | ≈ 1.5% each |

- **Jigsaw splits** are frozen (seed 42) after removing exact duplicates and any text that appears in more than one split. Pool and validation come from the official training set; the test set is the official scored test set, so test labels are never seen during development.
- **Amazon levels** are built *after* splitting: each lower level keeps every negative review and a fixed nested subset of the positives, so the levels differ only in how rare the positives are.
- `[TODO Thiago: confirm the final Banking77 intents and the Amazon levels actually run.]`

### 3.4 Encoders

| Encoder | Type | Dimension | Pool embedding time (A100, Jigsaw) |
|---|---|---|---|
| all-MiniLM-L6-v2 | Symmetric similarity | 384 | 47 s |
| all-mpnet-base-v2 | Symmetric similarity | 768 | 225 s |
| bge-base-en-v1.5 | Retrieval | 768 | 220 s |

No encoder is fine-tuned. Each uses its own maximum sequence length.

## 4. Samplers

All samplers return exactly B distinct rows and see labels only through the oracle.

**Random.** B rows uniformly at random: the Chung et al. baseline.

**Query search.** Embed a query, then label the B rows with the highest cosine similarity. We write the query as an **example row** (for threat: *"I am going to find you and kill you."*) rather than a description of the predicate (*"a threat of violence or harm against someone"*). §5.3 shows why.

**LTS-lite.** A light version of LTS [2]. Pool rows are clustered once with k-means (k = 50) in one encoder. Each round, Thompson sampling draws from Beta(1 + wins, 1 + losses) for every cluster that still has unlabeled rows, and the cluster with the largest draw supplies a batch of 25 rows. Within the cluster, rows that a logistic regression trained on the labels so far predicts as positive come first; the rest of the batch is random. A cluster wins when its batch contains a positive. Wins and losses decay by 0.99 each round. Differences from LTS: k-means instead of topic clusters, a logistic regression instead of BERT, a batch of 25 instead of 200, and a "found a positive" reward instead of "validation F1 improved".

**Warm start.** Before the first bandit round, label the 75 rows most similar to the example sentence. Those 75 labels count against the budget and update the bandit's statistics like any other batch. Any sampler can follow a warm start; we test LTS-lite and random rows as followers.

**Varied, pooled warm start.** The warm start can draw on several example sentences and several encoders. The (sentence, encoder) pairs take turns adding their most similar unlabeled rows until 75 rows are labeled. We test one sentence vs five hand-written sentences that cover different kinds of the predicate (for threat: direct, veiled, against property, conditional, assault), through one encoder or all three.

**Two-level bandit (our original proposal).** Thompson sampling at two levels: first choose an encoder, then a cluster within that encoder's k-means clustering, then label a batch as in LTS-lite. Options:
- **Shared labels:** every labeled row updates its cluster in *every* encoder, not only the encoder that proposed it.
- **Warm start:** one query-seeded batch per encoder before the bandit starts.
- **Encoder reward:** binary (the batch found a positive) or the share of positives in the batch.
- **Flat variant:** every (encoder, cluster) pair as one arm, to test whether the hierarchy matters.

## 5. Results on Jigsaw

All results use the bge proxy, 10 seeds and B ∈ {100, 250, 500, 1,000} unless stated otherwise. The MiniLM proxy gives the same picture. Ceilings with all 143K pool labels: threat F1 0.48, identity_hate F1 0.52.

**Table 1. Test F1 (mean of 10 seeds) and positives found.** Query search is deterministic (one run).

| Method | threat F1 at 100 / 250 / 500 / 1,000 | threat positives at 1,000 | identity_hate F1 at 100 / 250 / 500 / 1,000 | identity_hate positives at 1,000 |
|---|---|---|---|---|
| Random | 0.04 / 0.13 / 0.15 / 0.29 | 4 | 0.14 / 0.22 / 0.33 / 0.40 | 11 |
| Query search (bge) | 0.11 / 0.28 / 0.30 / 0.37 | 218 | 0.27 / 0.30 / 0.33 / 0.41 | 191 |
| LTS-lite (bge), cold | 0.03 / 0.13 / 0.21 / 0.32 | 29 | 0.06 / 0.17 / 0.28 / 0.44 | 76 |
| Warm start + random rows | **0.44** / 0.42 / 0.42 / 0.41 | 57 | 0.31 / 0.34 / 0.35 / 0.38 | 32 |
| Warm start + LTS-lite (bge) | 0.41 / 0.41 / 0.43 / **0.48** | 114 | 0.33 / 0.35 / 0.37 / 0.42 | 143 |
| Warm start + LTS-lite (MiniLM) | 0.35 / 0.38 / 0.38 / 0.42 | 114 | 0.31 / 0.36 / **0.42** / **0.48** | 153 |
| Two-level bandit, shared labels + warm start | 0.41 / 0.40 / 0.43 / 0.46 | 139 | 0.33 / 0.36 / 0.38 / 0.43 | 158 |
| Ceiling (all 143K pool labels) | 0.48 | 427 | 0.52 | 1,257 |

Source: `results/bandit_bge-base-en-v1.5.csv`.

![Figure 2: test F1 vs budget on Jigsaw](../results/figures/paper_f1_vs_budget.png)

*Figure 2. Test F1 vs label budget on Jigsaw (bge proxy; mean of 10 seeds, shaded ±1 sd; query search is one deterministic run). Made by `scripts/plot_paper_figures.py`.*

### 5.1 Random sampling fails at low prevalence

On threat, only 2 of 10 random samples of 100 rows contain a positive, and 7 of 10 at 250 and 500. Mean F1 stays at 0.15 or below up to 500 labels and reaches 0.29 at 1,000, which is 60% of the ceiling. Random sampling on identity_hate (0.88%) does better but still trails the warm-start methods at every budget below 1,000. This is the failure the project targets.

### 5.2 RQ1: do encoders find different positives?

We measured, with the true labels and only as a retrospective diagnostic, how the three encoders arrange the positives (`results/encoder_diagnostics.csv`).

- **Clusters concentrate positives in every encoder.** The 5 richest of 50 k-means clusters hold 69–79% of all positives while covering 10–13% of the pool. Cluster-level search is viable in all three spaces.
- **At the cluster level the encoders mostly agree.** The positives in their top-5 clusters overlap with Jaccard 0.70–0.78. Using all three raises the reachable share from 78–79% (bge alone) to 91%.
- **At the query level they disagree.** For the same query, the encoders' top-1,000 rows overlap with Jaccard 0.22–0.29. On identity_hate the positives they find also differ (Jaccard 0.36–0.41): the union finds 283 positives against 174 for the best single encoder, 63% more. On threat the positives overlap more (0.62–0.65; the union adds 20%).
- **bge is the best single encoder** on both ceilings (F1 0.48 and 0.52, about +0.05 over MiniLM and mpnet) and on cluster concentration.

**Answer to RQ1:** the encoders are complementary, but much more in *what a query retrieves* than in *how clusters hold positives*. That distinction predicts the RQ3 result: a bandit that works at the cluster level has little to choose between, while pooling query results has something to gain.

### 5.3 RQ2: the warm start is the biggest lever

**How the query is written matters.** With MiniLM, a symmetric similarity model, the query written as an example comment finds 179 threats in its top 1,000 rows; a description of the predicate finds 8. On identity_hate the description found no positive at all in its top 100. Example rows look like the data; descriptions do not.

**Query search alone finds many positives but trains a mediocre proxy.** Query search on bge finds 218 threats in 1,000 labels, half of all pool threats, yet its proxy scores only 0.37. It keeps labeling near the query, so its positives are alike and its negatives are unrepresentative of the table.

**Cold LTS-lite has a cold-start problem.** With no warm start, the bandit explores clusters blindly until a batch hits a positive. At 100 labels it finds 0.2 threats on average and scores F1 0.03, no better than random. Its seed spread is large (F1 sd up to 0.17 at budgets of 500 and below).

**The warm start fixes it.** Labeling 75 query-seeded rows first gives the bandit about 55 threats (24 identity_hate positives) to start from.

**Table 2. Warm minus cold, test F1** (paired 95% CI; bold = significant). Source: `results/bandit_pairs_bge-base-en-v1.5.csv`.

| Follower | Predicate | B = 100 | 250 | 500 | 1,000 |
|---|---|---|---|---|---|
| LTS-lite (bge) | threat | **+0.37** [+0.30, +0.44] | **+0.28** [+0.20, +0.37] | **+0.22** [+0.13, +0.32] | **+0.15** [+0.08, +0.24] |
| LTS-lite (bge) | identity_hate | **+0.28** [+0.20, +0.34] | **+0.18** [+0.08, +0.27] | +0.09 [−0.01, +0.19] | −0.03 [−0.07, +0.01] |
| LTS-lite (MiniLM) | threat | **+0.34** [+0.29, +0.39] | **+0.31** [+0.25, +0.38] | **+0.25** [+0.17, +0.35] | **+0.13** [+0.06, +0.22] |
| LTS-lite (MiniLM) | identity_hate | **+0.22** [+0.13, +0.30] | **+0.12** [+0.04, +0.20] | **+0.10** [+0.03, +0.20] | +0.03 [−0.00, +0.06] |
| Random rows | threat | **+0.40** [+0.33, +0.47] | **+0.29** [+0.20, +0.38] | **+0.27** [+0.19, +0.35] | **+0.12** [+0.06, +0.19] |
| Random rows | identity_hate | **+0.17** [+0.09, +0.25] | **+0.13** [+0.03, +0.23] | +0.02 [−0.03, +0.07] | −0.02 [−0.05, +0.01] |

"Random rows" compares warm start + random rows with plain random sampling.

- **On threat the warm start wins at every budget.** Warm start + LTS-lite on bge reaches F1 0.41 with 100 labels and **0.48 at 1,000, equal to the ceiling** from all 143K pool labels. Random sampling reaches 0.29 with 1,000 labels.
- **On identity_hate the gain fades with budget.** It is large at 100–250 labels and no longer significant at 1,000, where cold LTS-lite has found enough positives on its own (0.44 vs 0.42 warm, a tie).
- **Seed spread drops.** Warm variants have F1 standard deviations of 0.02–0.04; cold LTS-lite reaches 0.13–0.17 at budgets of 500 and below.
- **Cluster search after the warm start still helps.** The two-level bandit with a warm start beats warm start + random rows at 1,000 labels (+0.05 F1 on threat, +0.045 on identity_hate, both significant), and beats query search on bge at every threat budget. At 100 labels on threat, though, warm start + random rows (0.44) is as good as anything: the warm start alone is most of the effect at small budgets.

**Answer to RQ2:** query search finds positives far faster than random, but on its own it trains a mediocre proxy. Used as a warm start in front of LTS-lite, it gives the best proxy at nearly every budget, and makes small budgets usable at all.

### 5.4 RQ3: choosing an encoder online does not help; combining encoders can

**Claim:** several encoders help when their results are pooled, not when a bandit chooses among them.

**Table 3. Choose vs combine** (paired F1 difference with 95% CI; bold = the CI excludes 0). Sources: `results/bandit_pairs_bge-base-en-v1.5.csv` (choose), `results/warm_start_pairs_bge-base-en-v1.5.csv` (combine).

| Comparison | Predicate | B = 100 | 250 | 500 | 1,000 |
|---|---|---|---|---|---|
| Choose: bandit − LTS-lite on bge | threat | −0.001 [−0.032, +0.035] | −0.006 [−0.033, +0.022] | −0.001 [−0.033, +0.029] | −0.014 [−0.045, +0.016] |
| Choose: bandit − LTS-lite on bge | identity_hate | −0.002 [−0.033, +0.030] | +0.011 [−0.016, +0.042] | +0.012 [−0.019, +0.047] | +0.014 [−0.019, +0.051] |
| Choose: bandit − LTS-lite on MiniLM (best in hindsight) | identity_hate | +0.023 [−0.012, +0.059] | +0.003 [−0.025, +0.030] | **−0.042** [−0.072, −0.014] | **−0.046** [−0.080, −0.014] |
| Combine: 3 encoders − 1, five sentences, LTS-lite on MiniLM | identity_hate | **+0.084** [+0.060, +0.111] | **+0.052** [+0.024, +0.083] | **+0.044** [+0.015, +0.073] | +0.024 [−0.017, +0.062] |
| Combine: 3 encoders − 1, one sentence, LTS-lite on MiniLM | threat | **+0.043** [+0.013, +0.074] | **+0.034** [+0.011, +0.058] | +0.024 [−0.004, +0.050] | +0.011 [−0.018, +0.039] |

All comparisons share the same warm start within a row.

![Figure 3: choose vs combine](../results/figures/paper_choose_vs_combine.png)

*Figure 3. Table 3 as paired differences with 95% CIs; filled markers exclude 0. Made by `scripts/plot_paper_figures.py`.*

**Choosing.**
- With the same warm start, the two-level bandit ties single-encoder LTS-lite on bge at every budget on both predicates. So do the flat variant and the variant without shared labels.
- **The best encoder depends on the predicate,** but the bandit does not learn it. LTS-lite on bge is best for threat (0.48 at 1,000); LTS-lite on MiniLM is best for identity_hate (0.48), significantly above the bandit at 500 and 1,000 labels. The bandit splits its rounds roughly evenly across encoders (22–47% each), and on identity_hate it favours mpnet, the weakest encoder there.
- **Rewarding the share of positives per batch does not fix it.** It moves identity_hate rounds away from mpnet but toward bge, not MiniLM, and ties the binary reward on F1.
- **Two exceptions,** both with the MiniLM proxy at small budgets: the bandit beats LTS-lite on bge by +0.068 [+0.012, +0.124] on threat at 100 labels, and LTS-lite on MiniLM by +0.033 [+0.0003, +0.067] on identity_hate at 250. At 1,000 labels it ties or loses everywhere.

**Why choosing fails.**
1. **The reward measures the wrong thing.** The bandit is paid for positives found, but proxy quality follows their variety. On identity_hate at 1,000 labels, the bandit finds 167.5 positives and scores F1 0.44; LTS-lite on MiniLM finds 152.6 and scores 0.47. On threat, query search finds 218 positives (0.37) and warm LTS-lite on bge 114 (0.48).
2. **The reward barely varies.** After the warm start, identity_hate batches average about 4 positives, so nearly every batch earns the binary reward whichever encoder proposed it.
3. **The arms look alike.** At the cluster level, where the bandit operates, the encoders' positives overlap with Jaccard 0.70–0.78 (§5.2), and a 1,000-label run has only about 37 rounds to tell them apart.

**Combining.**
- A warm start pooled over three encoders and five sentences adds 0.04–0.08 F1 on identity_hate at 100–500 labels for LTS-lite on MiniLM, exactly where §5.2 found the encoders' query results to differ most.
- **It is not a free win.** With one sentence, three encoders cost LTS-lite on MiniLM 0.03 F1 on identity_hate at 500 and 1,000 labels; LTS-lite on bge ties in all 16 cells; the random follower is mixed.

**Answer to RQ3:** no. A feedback-driven policy that chooses among embedding spaces does not beat the best fixed encoder at a fixed label budget. This is the negative answer to our primary hypothesis. The encoders *are* complementary, but the way to use that is to pool their query results, not to learn which one to trust.

### 5.5 Variety vs count

Two results suggest that *which* positives are labeled matters more than how many:
- Query search finds the most positives but trains a weaker proxy than LTS-lite (§5.3).
- On identity_hate, five varied example sentences beat one at 100 labels for every follower (+0.04 to +0.08 F1), and lower the seed spread, even though they find fewer warm positives (17 vs 24).

But variety is not free. On threat, the four extra sentences retrieve far fewer threats than the original (the warm start loses 40% of its positives: 33 vs 55), and five sentences are worse or tied (−0.02 to −0.05). Within the warm start + follower methods, positives found still tracks F1 at 500 labels and above (Spearman ρ 0.6–0.8). **Our reading: variety helps when it does not cost many positives.** A likely reason for the predicate split is that the original identity_hate sentence covers only race and religion, while the label also covers sexual orientation, nationality and gender; the original threat sentence already describes the typical threat. We have not tested this directly (§8).

## 6. Results on Amazon Polarity and Banking77

`[TODO Thiago, after R7. Suggested content:]`
- `Chung check: random sampling at 50% positives comes close to the ceiling.`
- `F1 vs budget at each Amazon level (50 → 0.1%): where random stops working and the warm start starts to matter.`
- `Banking77: the four intents, warm start 1 vs 5 sentences (docs/example_sentences.md), and whether close sibling intents confuse query search.`
- `Optional (R8): the three-encoder combine test on the new datasets.`
- `One paragraph: which Jigsaw findings generalise and which do not.`

## 7. Cost

`[Deep: this is a starting version from docs/15 §6. Replace with your section, add the table-size plot and the C4 break-even share of positives from Amazon.]`

**Cost of one filter query** on a table of N rows with method m and B labels:

```
C_m(N, B) = C_embed,m(N) + B · p_label + C_sample,m(B) + C_train(B) + C_infer(N) + f_m(B) · N · p_label
```

where f_m(B) is the share of runs in which no proxy could be trained, so the query falls back to the LLM on every row. The baseline is the LLM on every row, N · p_label. Central prices: $0.02 per LLM label (from LTS [2]: about $40 for 2,000 GPT-4 labels) and $2.50 per A100 GPU-hour; CPU time is charged at the GPU price, an intentional overestimate.

**Findings on Jigsaw** (N = 143,354, bge proxy, cached embeddings; the LLM on every row costs $2,867):
1. **Labels are almost the whole bill.** Embedding, sampling, training and scoring add at most about $0.35 per query (three encoders embedded on the fly), against $2–20 of labels. The costliest sampler run uses about $0.015 of compute. LTS retrains BERT every round; LTS-lite fits a logistic regression in milliseconds and runs 1,000 labels in 6–21 s on 8 CPUs.
2. **Random sampling's failures are what cost money.** At 100 labels on threat, 8 of 10 random runs fall back to the LLM: an expected $2,296, a saving of only 1.25×. Every warm-start method trains a proxy in all runs and costs $2.00 (≈ 1,430×).
3. **At equal budgets all methods cost about the same, so they differ in quality per dollar.** On threat, warm start + LTS-lite reaches 90% of the ceiling with about 500 labels ($10); random does not reach it within 1,000 ($20).
4. **Combining encoders pays for itself on identity_hate:** the pooled three-encoder warm start reaches 80% of the ceiling with about 630 labels against about 980 for warm start + LTS-lite on bge, about 340 fewer labels for $0.19 more embedding.

**Sensitivity:**
- If the validation labels used to pick the threshold also had to come from the LLM, every method would pay $319 more, and savings would fall to about 9×. The ranking of methods does not change.
- Counting runs below 90% of the ceiling as failures, most runs fail at 100 labels: our budgets buy a usable proxy, not a near-ceiling one.

`[TODO Deep/C4: break-even share of positives from the Amazon levels, and the plot of total cost vs N.]`

## 8. Limitations

- **No real LLM.** Human labels stand in for the LLM, so label noise and latency are not modeled. LTS reports large quality differences between LLM labelers (GPT-4 vs Llama-8B), so real-LLM results could differ.
- **Hand-written example sentences.** One set per predicate, written by us. The warm start depends on the wording (22× difference between an example and a description), and we did not test LLM-generated sentences or measure the variance across writers.
- **Diversity is measured only indirectly.** `pos_spread` is a distance in one embedding (bge). Jigsaw has no subtype labels, so "variety beats count" is inferred from F1 patterns, not from verified subtype coverage.
- **Low ceilings.** A logistic regression on frozen embeddings reaches only F1 0.48–0.52 with every pool label. Threat warm-start methods sit close to the ceiling, which leaves little room to separate them.
- **Validation labels are free in our setup.** The threshold is picked on a 15,929-row human-labeled split shared by every method. In deployment those labels cost money too (§7).
- **Few predicates.** Two on Jigsaw; `[TODO Thiago: update with the final Amazon and Banking77 coverage]`.
- **Multiple comparisons.** We report many paired comparisons and do not correct for them. Best-vs-best comparisons pick both winners after the fact.

## 9. Conclusion and future work

At very low prevalence, the sampling step decides whether a proxy model works at all. Random sampling, the default in current proxy pipelines, cannot train a proxy in most runs at 100 labels on a 0.3% predicate. Starting the search from a query written like an example row, then letting a cheap cluster bandit choose the rest, trains a proxy at ceiling quality on Jigsaw threat with 1,000 labels and at 85% of ceiling with 100, for a few cents of compute. Our original hypothesis, that a bandit can learn which embedding model to search in, did not hold: the encoders are complementary, but a reward that counts positives cannot see which encoder produces the better training set. Pooling encoders and example sentences in the warm start is the better way to use them.

**Future work:**
- A reward aligned with proxy quality, for example crediting rows the current proxy gets wrong, or validation-F1 gain as in LTS, at the cost of a retrain per round.
- Search around positives already found (SEALS, AnchorAL) after the warm start.
- LLM-generated example sentences and keyword rules, and a real LLM labeler with agreement checked against human labels.
- Picking the threshold with fewer labels, which drives the remaining cost (§7).
- A direct measure of positive subtypes, from datasets with subtype labels.

## References

[1] Y. Chung et al. "100x Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models." *Proceedings of the ACM on Management of Data (SIGMOD)*, 2026. doi:10.1145/3802002.

[2] J. S. Barbosa et al. "A Cost-Effective LLM-based Approach to Identify Wildlife Trafficking in Online Marketplaces." *Proceedings of the ACM on Management of Data (SIGMOD)*, 2025. doi:10.1145/3725256.

[3] Sentence Transformers. "all-MiniLM-L6-v2" model card. Hugging Face.

[4] M. Lesci and A. Vlachos. "AnchorAL: Computationally Efficient Active Learning for Large and Imbalanced Datasets." *NAACL*, 2024. https://aclanthology.org/2024.naacl-long.467/

[5] C. Coleman et al. "Similarity Search for Efficient Active Learning and Search of Rare Concepts." *AAAI*, 2022. https://arxiv.org/abs/2007.00077

[6] J. Attenberg and F. Provost. "Why Label When You Can Search? Alternatives to Active Learning for Applying Human Resources to Build Classification Models Under Extreme Class Imbalance." *KDD*, 2010. `[TODO: verify the details before citing.]`

`[TODO: add citations for all-mpnet-base-v2, bge-base-en-v1.5, Jigsaw, Amazon Polarity / MTEB and Banking77.]`

## Figure plan (for C5 / P6)

| # | Figure | Source | Status |
|---|---|---|---|
| 1 | Pipeline and method overview (warm start → LTS-lite → fixed proxy) | `docs/figures/method_overview.svg` (needs updating: it shows the two-level bandit as the main method) | To update |
| 2 | Test F1 vs budget, Jigsaw, one panel per predicate (Table 1 methods) | `results/figures/paper_f1_vs_budget.png` (`scripts/plot_paper_figures.py`) | Done |
| 3 | Choose vs combine (Table 3 as a forest plot of paired differences) | `results/figures/paper_choose_vs_combine.png` (`scripts/plot_paper_figures.py`) | Done |
| 4 | F1 vs budget across Amazon prevalence levels; break-even share of positives | Amazon results (R7) | Waiting on runs |
| 5 | Total cost vs table size N | `results/cost_table_*.csv` | Deep (C4) |
