# EmbedSeek: guide for teammates (final week, Dec 2–10)

Start here. This page tells you what the project is, what is already done, what your part is, and where everything lives. You do **not** need cluster access: everything for your part is in this repo.

**Deadlines:**
- **Thu Dec 3, morning:** example sentences (Teammate B, §4.1). They unblock the runs.
- **Mon Dec 7:** full draft of the paper. No new experiments after this day.
- **Thu Dec 10:** paper and talk due.

## 1. The project in five sentences

1. Databases can now run LLM filters such as `AI.IF('this comment contains a threat', comment)`, but calling an LLM on every row is too expensive.
2. The usual shortcut (Chung et al., SIGMOD 2026) labels a small **random** sample with the LLM, trains a cheap logistic-regression **proxy** on sentence embeddings, and runs the proxy on the whole table.
3. That fails when matching rows are rare: 500 random labels at 0.3% positives contain about one positive, and nothing can be learned from it.
4. We study **how to pick which rows to label** so the proxy sees enough, and varied enough, positives. This is Direction B of the course handout.
5. Our best method labels the rows most similar to a few example sentences first (the "warm start"), then lets a cluster bandit (LTS-lite) choose the rest. On Jigsaw threat it reaches F1 0.41 with 100 labels, while random sampling reaches only 0.29 with 1,000.

**Labels:** we have not called a real LLM. The human labels in each dataset play the role of the LLM: a sampler can only see a label after asking for it.

## 2. Where we are

| Piece | Status |
|---|---|
| **Jigsaw** (naturally rare dataset): all samplers, 10 seeds, paired confidence intervals | ✅ Done (docs/06, docs/10–12) |
| **RQ3** (does a bandit that chooses among embedding models beat a fixed one?) | ✅ Answer: no. Pooling the models helps, though (docs/14 §2) |
| **Amazon Polarity** (reproduces Chung et al.; positives cut from 50% down to 0.1%) and **Banking77** (nuanced intents) | ⏳ Split and tested; embedding running on the cluster now |
| **Direction E** (the cost model) | ❌ Not started: Teammate A |
| **Paper and slides** | ❌ Not started: Teammate B leads, everyone writes their own part |

We answer **B (finding positives cheaply)** as the main question, and **E (the cost model)** with one clear finding. The handout allows one main direction ("Pick one direction as your main question, or combine two").

## 3. Who does what

| Person | Owns | Hands over |
|---|---|---|
| **Thiago** | Everything on the cluster: embeddings, the runner and runs for the new datasets, results tables, the new-dataset results section | Result files to A (Jigsaw now; Amazon around Sat Dec 5), tables to B |
| **Teammate A** | **The cost model (§5):** the equation, the cost table, two plots, the cost section of the paper and its slides | Cost section and figures by Mon Dec 7 |
| **Teammate B** | **Example sentences (§4.1)**, then the paper's outline, intro, related work, method and Jigsaw results; assembles the draft and the slides | Sentences by Thu Dec 3 morning; draft Mon Dec 7; slides Tue Dec 8 |

Everyone reads the full draft on Mon Dec 7, sends slides for their own part on Tue Dec 8, and rehearses on Wed Dec 9.

The day-by-day plan, with task numbers and fallbacks, is in [docs/14_final_week_plan.md](docs/14_final_week_plan.md).

## 4. Teammate B: example sentences and the paper

### 4.1 Example sentences (about 1 hour, due Thu Dec 3 morning)

The warm start needs **five example sentences per predicate**: one main sentence and four variants that cover different ways the same thing shows up. There are five predicates, so 25 sentences in all.

| Dataset | Predicate (a row matches when…) |
|---|---|
| Amazon Polarity | the product review is negative |
| Banking77 | `card_arrival`: the customer asks when their new card will arrive |
| Banking77 | `pending_card_payment`: the customer asks why a card payment is still pending |
| Banking77 | `transfer_not_received_by_recipient`: the customer says a transfer they sent has not reached the recipient |
| Banking77 | `wrong_exchange_rate_for_cash_withdrawal`: the customer complains about the exchange rate on a cash withdrawal |

**Rules:**
- Write each sentence **like a real row**: a short Amazon review, or a message a bank customer would type. Do not write a description of the predicate.
  - Good: "Where is my card? I ordered it two weeks ago."
  - Bad: "A question about card delivery."
- **Do not copy or adapt rows from the datasets.** The sentences must come from your own head, as a user writing a query would. Otherwise we tune to the data we evaluate on.
- Make the four variants **different kinds** of the same thing: a different tone, length, wording, or situation. Varied sentences helped on Jigsaw (docs/12).
- For the Banking77 intents, stay clear of the close siblings. For example, `card_arrival` is not `card_delivery_estimate`, and `pending_card_payment` is not `pending_transfer`. You may read the 77 intent **names** on the [dataset page](https://huggingface.co/datasets/mteb/banking77).

**Where:** put them in `docs/example_sentences.md`, one heading per predicate with the main sentence first, and push. For reference, Jigsaw's main threat sentence was "I am going to find you and kill you."

### 4.2 The paper

**Check first:** the course's required format, page limit and talk length.

**Sections you can write now** (the results already exist):
- **Intro:** the problem in §1 above; the gap between Chung et al. and LTS (handout, "The gap").
- **Related work:** notes on Chung et al., LTS, SEALS and AnchorAL are in [docs/papers/](docs/papers/00_index.md). docs/12 §6 explains where the warm start comes from (it is known practice; our contribution is the evidence). Read Attenberg & Provost (KDD 2010) before citing it.
- **Method:** the samplers, the proxy and the evaluation protocol. See README §3, §4 and §6, and [docs/08](docs/08_metrics_reference.md) for how each metric is computed.
- **Jigsaw results:**
  - RQ1, whether the encoders find different positives: [docs/10](docs/10_encoder_diagnostics.md).
  - RQ2, the warm start and LTS-lite: [docs/06](docs/06_baseline_results.md), [docs/11](docs/11_bandit_results_and_next_directions.md), [docs/12](docs/12_varied_warm_start.md).
  - RQ3, choose vs combine: [docs/14](docs/14_final_week_plan.md) §2, which already has the table and the suggested claim.

Thiago writes the new-dataset results section and Teammate A the cost section; you merge them into the draft by Mon Dec 7.

## 5. Teammate A: the cost model (Direction E)

### 5.1 What it is

A proxy exists to save money compared with asking the LLM about every row. So far we compare methods by F1 at a fixed number of labels. The cost model turns that into **total cost per query**, so we can say which method is cheapest for a given quality, and when.

**Total cost of one filter query on a table of N rows:**

```
cost = embed the N rows                   (once; the same for every proxy method)
     + B labels × price per LLM label
     + the sampler's own compute          (random ≈ 0; LTS-lite retrains a small model each round)
     + training the proxy on B labels
     + running the proxy on the N rows
     + fallback: if the proxy is not good enough, the LLM on all N rows anyway
```

**The baseline to beat:** asking the LLM about all N rows, which costs N × the price per label.

### 5.2 What we already have

| Cost | Where it comes from |
|---|---|
| Embedding | **Measured.** [`results/embedding_costs.csv`](results/embedding_costs.csv): seconds per split and model on an A100. For example, bge takes 220 s for Jigsaw's 143K pool rows. Thiago adds the new datasets after the cluster job |
| LLM labels | The budget B (100, 250, 500, 1,000). The **price per label is an assumption**: take it from Chung et al. or the LTS paper (LTS reports $40 of GPT-4 labeling per task, against $320–$14,000 for GPT-4 on every ad), and show a range of prices so the conclusion does not hinge on one number |
| Sampler compute | **Measured.** The `sample_secs` column in `results/bandit_*.csv` and `results/warm_start_*.csv` |
| Training and inference | **Not measured yet.** The proxy is a logistic regression on 768-number vectors; time it on your laptop with random arrays of the same shape, and note the hardware |
| Fallback | **Measured indirectly.** The `trained` column (0 when the sample had no positive, so no proxy could be trained) and `f1` across the 10 seeds give how often a method fails |

**A worked example from our data** (Jigsaw threat, 0.3% positives, bge proxy; `results/bandit_bge-base-en-v1.5.csv`; the ceiling F1 with all 143K labels is 0.48):

| Method | Labels | F1 (mean of 10) | Runs that could train a proxy | Sampler time |
|---|---|---|---|---|
| Random | 100 | 0.04 | 2 of 10 | 0 s |
| Random | 1,000 | 0.29 | 10 of 10 | 0 s |
| Warm start + LTS-lite | 100 | 0.41 | 10 of 10 | 0.05 s |
| Warm start + LTS-lite | 1,000 | 0.48 | 10 of 10 | 22 s |

**How to read it:**
- The smart sampler gets with 100 labels what random cannot get with 1,000, and its extra compute is under a minute of CPU.
- With random at 100 labels, 8 of 10 runs cannot train a proxy at all, so those queries fall back to the LLM on every row.
- Unless LLM labels are nearly free, the smart sampler pays for itself many times over. The cost section should make that statement with numbers and a stated price.

**Selecting methods in the result files:**

| Method | `sampler` | `variant` |
|---|---|---|
| Random | `random` | (any) |
| Warm start + LTS-lite on bge | `lts_lite` | `bge-base-en-v1.5+warm` |
| Query search | `query` | `bge-base-en-v1.5` |

Average over `seed`.

### 5.3 The two questions the handout asks

1. **Break-even share of positives** (needs the Amazon results, around Sat Dec 5):
   - At 50% positives, random sampling already works (Chung et al.), so the smart sampler only adds overhead.
   - As positives get rarer, random needs more labels or fails.
   - **The plot:** labels needed to reach 90% of the ceiling F1, against the share of positives (50, 20, 5, 1, 0.5, 0.1%), one line per method. The break-even is where the lines separate.
2. **Break-even table size** (on paper, no new runs; start now):
   - Embedding and inference grow with N, but labels do not.
   - For a small table, asking the LLM about every row is cheaper than building a proxy.
   - **The plot:** total cost against N, for the LLM alone and for each proxy method, at the assumed price per label. Use each method's failure rate as the chance of paying the fallback.

### 5.4 What to deliver (about 2.5 days)

| When | What |
|---|---|
| Wed–Thu | The equation with every term defined, your price assumptions with sources, and training and inference timings |
| Fri | The Jigsaw cost table, plus the labels each method needs to reach 90% of the ceiling. Interpolate between budgets; write "> 1,000" if a method never gets there |
| Fri–Sat | The table-size plot |
| Sun | The share-of-positives plot, from the Amazon results |
| Mon | A one-page cost section for the paper, and 2–3 slides |

Write your analysis as a script or notebook in `scripts/` or `notebooks/`, so the numbers can be re-run.

## 6. Where things are

| Path | What |
|---|---|
| `README.md` | Full project description, status (§7) and results so far |
| `docs/14_final_week_plan.md` | This week's plan, decisions, the RQ3 table, fallbacks |
| `docs/13_handout_gaps_and_new_datasets.md` | Our check against the course handout; details of the two new datasets |
| `docs/06`, `docs/10`–`docs/12` | Experiment write-ups (baselines, encoder diagnostics, bandit, varied warm start) |
| `docs/papers/` | Notes on the papers we cite |
| `results/*.csv` | Every run (one row per method × predicate × budget × seed); `*_pairs_*` files hold paired differences with 95% CIs |
| `results/embedding_costs.csv` | Embedding times, for the cost model |
| `data/` | Not in git (too large). You do not need it for your part |

**Setup** (only if you want to run code): `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .` Reading the CSVs needs only pandas.

**Questions:** ask Thiago, or comment on the plan in docs/14. Please don't edit `results/` or `data/` by hand: the numbers must come from scripts.
