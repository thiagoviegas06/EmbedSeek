# EmbedSeek: Finding Needles Cheaply

**Query-seeded sampling for proxy models over rare semantic filters**

NYU Data Engineering, Fall 2026, Project 6 · Thiago Viegas, Deep Paghdal, Prashanth Sreenivasan

- **How to run the code:** [INSTRUCTIONS.md](INSTRUCTIONS.md). Rebuilding the paper's tables and figures from the committed results takes about 5 minutes and needs no data.
- **Paper:** [paper/main.tex](paper/main.tex) (ACM two-column; compile on Overleaf).

---

## 1. The problem

Databases now support **semantic filters**, SQL predicates evaluated by an LLM:

```sql
SELECT comment FROM comments WHERE AI.IF('contains a credible threat', comment);
```

Calling an LLM on every row is slow and expensive. The standard fix, from Chung et al. (SIGMOD '26), is a **proxy model**:
1. The LLM labels a small random sample.
2. A cheap classifier (logistic regression on text embeddings) is trained on those labels.
3. The classifier scores the whole table.

This is over 100× cheaper at close to LLM accuracy.

**It breaks when matching rows are rare.** At 0.3% positives (Jigsaw `threat`), 100 random labels usually contain no positive, and no classifier can be trained. Chung et al. leave this "needle in a haystack" case open.

**Our question (Direction B of the course handout):** which rows should the LLM label, so that a proxy works when positives are rare? We also add one cost finding (Direction E): below what share of positives does smarter sampling pay for itself?

## 2. Setup

The pipeline has two stages, and **we vary only the first.** The proxy is the same for every method, so any difference in its quality comes from which rows were labeled.

```
STAGE 1 (varies)   unlabeled pool --> SAMPLER picks B rows --> ORACLE labels them
                                                                (human labels stand in for the LLM)
STAGE 2 (fixed)    logistic regression on bge-base embeddings of the B rows
                   --> threshold chosen on validation --> F1 on held-out test, at natural prevalence
```

**Samplers compared:**

| Sampler | What it does |
|---|---|
| Random | Uniform sample: what proxy pipelines do today |
| Query search | The B rows most similar to an example sentence |
| LTS-lite | Our re-implementation of LTS (Barbosa et al.): Thompson sampling over k-means clusters of one embedding |
| **Warm start** (ours) | Label the 75 rows nearest a few hand-written example sentences first, then hand over to LTS-lite or random rows |
| Two-level bandit (ours) | Thompson sampling that first picks an embedding model (MiniLM, mpnet, bge), then a cluster inside it |
| Combined warm start (ours) | Warm start pooled over three encoders and five example sentences |

**Datasets** (all human-labeled):

| Dataset | Why | Predicates | Share of positives |
|---|---|---|---|
| Jigsaw Toxic Comments | Naturally rare classes | `threat`, `identity_hate` | 0.30%, 0.88% |
| Banking77 | Nuanced predicates: one intent vs close sibling intents | 4 intents | about 1.5% each |
| Amazon Polarity | Reproduces Chung et al.; the share of positives is controlled | "the review is negative" | 50, 20, 5, 1, 0.5, 0.1% |

**Protocol:**
- Budgets of 100, 250, 500 and 1,000 labels, 10 seeds each.
- Every comparison is paired, with a 95% bootstrap CI over test rows and seeds. "Significant" means the CI excludes 0.
- Splits are frozen. Samplers see a label only after requesting it, and test labels are used only for final metrics. The test suite checks all of this.

## 3. Findings

### 3.1 Random sampling fails at low prevalence

On Jigsaw threat (0.3%), only 2 of 10 random samples of 100 rows contain a positive. With 1,000 random labels, F1 reaches 0.29, 60% of the ceiling. The ceiling is a proxy trained on all 143K pool labels: F1 0.48 on threat, 0.52 on identity_hate.

### 3.2 The warm start is the largest effect, on every dataset

Labeling the rows nearest an example sentence first, then letting LTS-lite fill the budget, gives:

| Jigsaw, test F1 | threat @100 | threat @1,000 | identity_hate @100 | identity_hate @1,000 |
|---|---|---|---|---|
| Random | 0.04 | 0.29 | 0.14 | 0.40 |
| Query search alone | 0.11 | 0.37 | 0.27 | 0.41 |
| LTS-lite, cold start | 0.03 | 0.32 | 0.06 | 0.44 |
| **Warm start + LTS-lite** | **0.41** | **0.48** | **0.33** | 0.42 |
| Ceiling (all pool labels) | 0.48 | 0.48 | 0.52 | 0.52 |

- On threat, the warm start gets 85% of the ceiling with 100 labels and reaches the ceiling at 1,000. Random sampling with 1,000 labels does worse than the warm start with 100.
- Warm minus cold LTS-lite is +0.37 F1 on threat at 100 labels and significant at every budget. On identity_hate the gain fades by 500–1,000 labels.
- **Wording matters.** A query written like a real comment ("I am going to find you and kill you.") finds 22× more threats than a description of the predicate (179 vs 8 in the top 1,000 rows).
- **It transfers.** On Banking77, warm beats cold LTS-lite in all 16 intent × budget cells (13 significant, +0.22 to +0.59 F1). With five sentences, it beats random at 100 labels on 3 of 4 intents.
- **More positives ≠ a better proxy.** Query search alone finds 218 threats in 1,000 labels but scores 0.37, because its positives all look alike. Warm start + LTS-lite finds 114 and scores 0.48.

### 3.3 The break-even share of positives is between 5% and 1%

Amazon Polarity, warm start + LTS-lite minus random, test F1 (**bold** = significant):

| Positives | 100 labels | 250 | 500 | 1,000 |
|---|---|---|---|---|
| 50% | **−0.08** | **−0.03** | **−0.01** | **−0.00** |
| 20% | **−0.13** | **−0.02** | **−0.01** | **−0.00** |
| 5% | **−0.10** | +0.00 | **+0.01** | **+0.01** |
| 1% | **+0.19** | **+0.10** | **+0.13** | **+0.04** |
| 0.5% | **+0.38** | **+0.37** | **+0.22** | **+0.17** |
| 0.1% | **+0.38** | **+0.35** | **+0.40** | **+0.31** |

- **Chung et al. reproduced:** at 50% positives, random sampling with 100 labels reaches F1 0.95 against a ceiling of 0.96. With common positives, random is all a proxy needs, and the warm start only skews the sample.
- From 1% down, the warm start wins at every budget. At 0.5% and 0.1%, random sampling does not reach 90% of the ceiling within 1,000 labels; the warm start does with 100–170.

![F1 vs share of positives](paper/figures/fig_breakeven.png)

### 3.4 Choosing an embedding model online does not help; combining them does (negative result)

Our original hypothesis was that a bandit could learn which embedding space to search. **It did not hold.**
- With the same warm start, the two-level bandit ties single-encoder LTS-lite at every budget.
- The best encoder depends on the predicate (bge for threat, MiniLM for identity_hate), but the bandit splits its rounds roughly evenly.

Why:
- The reward counts positives, while proxy quality follows their variety.
- After the warm start, almost every batch earns a reward, whichever encoder proposed it.
- At the cluster level the encoders look alike (Jaccard 0.70–0.78 between their top clusters).

At the **query** level they disagree (Jaccard 0.22–0.29 between their top 1,000 rows). On identity_hate, their union finds 63% more positives than the best single encoder. So **pooling** the encoders in the warm start helps at small budgets: +0.04 to +0.08 F1 on identity_hate at 100–500 labels. **Combine, don't choose.**

### 3.5 After the warm start, the rest matters less

- On Jigsaw, cluster search after the warm start still helps at 1,000 labels: +0.05 F1 over random rows.
- On Banking77 and Amazon, filling the budget with random rows is as good or better. At 100 labels it is significantly better on 2 of 4 intents and 5 of 6 Amazon levels.
- Once the warm start has found positives, random rows add variety.

### 3.6 Cost: labels are almost the whole bill

On Jigsaw (143K rows), running the LLM on every row costs about $2,870 at $0.02 per label.
- **Compute is negligible.** Embedding, sampling, training and scoring add at most about $0.35 per query. An LTS-lite run takes 6–21 s on 8 CPUs.
- **Failed runs are what cost money.** At 100 labels on threat, 8 of 10 random runs train no proxy and fall back to the LLM, so the expected saving is only 1.25×. Every warm-start run trains a proxy: about 1,430× cheaper.
- **Rule of thumb:** above about 5% positives, random sampling is the cheapest correct choice. Below about 1%, use the warm start.

### 3.7 Robustness

- The new datasets were re-run with a second, independently written set of example sentences (`sentences/example_sentences_claude.md`).
- The two sets agree on the outcome in 242 of 280 comparison cells. Only one cell is significant in opposite directions (query search alone, Amazon 0.5%, 500 labels).
- All Jigsaw results hold with MiniLM as the proxy's features instead of bge.

## 4. Limitations

- **No real LLM.** Human labels stand in for the LLM, so label noise and latency are not modeled.
- **Hand-written example sentences.** Two independent sets agree, but we did not test sentences written by an LLM.
- **Variety of positives is measured only indirectly**, through F1 patterns and an embedding spread.
- **Low ceilings on Jigsaw** (F1 0.48–0.52 with every label) leave little room to separate the best methods.
- **Validation labels are free** in our setup. Paying for them too would cut savings to about 9× on Jigsaw, without changing the ranking of methods.
- **No correction for multiple comparisons.**

## 5. Future work

- A bandit reward aligned with proxy quality rather than positive count.
- Searching around positives already found after the warm start (SEALS, AnchorAL).
- LLM-generated example sentences, and a real LLM labeler checked against human labels.

## 6. In progress: the original LTS, with and without our warm start

LTS-lite is our simplified re-implementation. `scripts/lts_full/` runs the authors' own LTS code on Jigsaw, with and without our warm start as its first round. Their code fine-tunes BERT, clusters with LDA topics and uses 2,000 labels. This tests whether the warm start helps the full method too. Results will be added when the GPU runs finish (see [INSTRUCTIONS.md](INSTRUCTIONS.md), last section).

## References

- Chung et al. *100x Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models.* PACMMOD (SIGMOD) 2026.
- Barbosa et al. *A Cost-Effective LLM-based Approach to Identify Wildlife Trafficking in Online Marketplaces* (LTS). PACMMOD 2025. Code: [VIDA-NYU/LTS](https://github.com/VIDA-NYU/LTS).
- Coleman et al. *Similarity Search for Efficient Active Learning and Search of Rare Concepts* (SEALS). AAAI 2022.
- Lesci and Vlachos. *AnchorAL: Computationally Efficient Active Learning for Large and Imbalanced Datasets.* NAACL 2024.
- Full list: [paper/refs.bib](paper/refs.bib).
