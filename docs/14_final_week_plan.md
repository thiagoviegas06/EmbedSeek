# Final week plan and the RQ3 reframing (2026-12-02)

**Summary:**
- **Directions:** B (finding positives cheaply) is the main direction. E (the cost model) gets one finding, from the Amazon sweep over shares of positives.
- **RQ3 is reframed:** several encoders help when their results are pooled, not when a bandit chooses among them. The evidence is already in hand (§2), so no new runs are needed.
- **Blocker:** everything about the new datasets waits on one embedding job (§4), so it goes in first.
- **Deadlines:** experiments freeze Mon Dec 7; the paper and the talk are due Thu Dec 10.

The team tracks task status in a shared doc. This file is the record of the plan and its decisions; docs/13 holds the handout check and the dataset details.

## 1. Decisions (Dec 2)

- **Directions: B as the main question, plus one E finding.** The handout allows this: "Pick one direction as your main question, or combine two."
- **RQ3, "does a bandit over embedding spaces beat the best fixed embedding?":**
  - The answer is no. That is a controlled negative result, which the proposal accepts ("A carefully documented negative result is fine").
  - The positive half: pooling encoders in the warm start helps where the encoders disagree (§2).
- **The E finding:** take the same random-vs-ours runs on Amazon at 50% down to 0.1% positives, and find the share of positives where the smarter sampler starts to pay off. The 50% level is also the Chung et al. reproduction.
  - **Fallback:** the Jigsaw cost table (§5).
- **Embeddings for the new datasets:**
  - bge (the proxy embedding) first.
  - MiniLM and mpnet go in a second job, used only for the combine test on the new datasets (task R8).
- **Cut, and named as future work in the paper:**
  - search around positives already found (SEALS, AnchorAL);
  - an LLM in the loop, or a run with a real LLM labeler;
  - a bandit over sampling strategies instead of encoders;
  - a bandit reward aligned with F1, for example crediting the rows the current proxy gets wrong;
  - a third Jigsaw predicate;
  - the PCA/UMAP figures.

## 2. RQ3: combine, don't choose

**Claim for the paper:** several encoders help when their results are pooled, not when a bandit chooses among them.
- With the bge proxy, choosing an encoder online never beat a fixed encoder.
- A warm start pooled over three encoders and five example sentences added 0.04–0.08 F1 on identity_hate at 100–500 labels.

**How to read the table:**
- Jigsaw, bge proxy, same warm start within each comparison.
- Each cell is the paired F1 difference with its 95% CI, over test rows and 10 sampler seeds.
- **Bold** means the CI excludes 0.

| Comparison | Predicate | B = 100 | B = 250 | B = 500 | B = 1,000 |
|---|---|---|---|---|---|
| Choose: bandit − LTS-lite on bge | threat | −0.001 [−0.032, +0.035] | −0.006 [−0.033, +0.022] | −0.001 [−0.033, +0.029] | −0.014 [−0.045, +0.016] |
| Choose: bandit − LTS-lite on bge | identity_hate | −0.002 [−0.033, +0.030] | +0.011 [−0.016, +0.042] | +0.012 [−0.019, +0.047] | +0.014 [−0.019, +0.051] |
| Choose: bandit − LTS-lite on MiniLM (best in hindsight) | identity_hate | +0.023 [−0.012, +0.059] | +0.003 [−0.025, +0.030] | **−0.042** [−0.072, −0.014] | **−0.046** [−0.080, −0.014] |
| Combine: 3 encoders − 1, five sentences, LTS-lite on MiniLM | identity_hate | **+0.084** [+0.060, +0.111] | **+0.052** [+0.024, +0.083] | **+0.044** [+0.015, +0.073] | +0.024 [−0.017, +0.062] |
| Combine: 3 encoders − 1, one sentence, LTS-lite on MiniLM | threat | **+0.043** [+0.013, +0.074] | **+0.034** [+0.011, +0.058] | +0.024 [−0.004, +0.050] | +0.011 [−0.018, +0.039] |

**Sources:**
- **Choose rows:** `results/bandit_pairs_bge-base-en-v1.5.csv`, comparing `hier_lts/share+warm` with `lts_lite/<encoder>+warm`.
- **Combine rows:** `results/warm_start_pairs_bge-base-en-v1.5.csv`, comparing `lts_minilm/<n>s-3enc` with `lts_minilm/<n>s-1enc`.

**Report these too:**
- **Two exceptions for "choose", both with the MiniLM proxy at small budgets:**
  - The bandit beats LTS-lite on bge by +0.068 [+0.012, +0.124] on threat at 100 labels.
  - It beats LTS-lite on MiniLM by +0.033 [+0.0003, +0.067] on identity_hate at 250.
  - At 1,000 labels it ties or loses everywhere.
- **Combining is not a free win:**
  - With one sentence, LTS-lite on MiniLM loses 0.029–0.033 on identity_hate at 500 and 1,000 labels.
  - LTS-lite on bge ties in all 16 cells (2 predicates × 1 or 5 sentences × 4 budgets).
  - The random follower is mixed: +0.022 at 100 and −0.032 at 500, five sentences, identity_hate.
- **With the MiniLM proxy,** the five-sentence combine gain on identity_hate is smaller: +0.038 at 100 and +0.038 at 250 labels, both significant.

**Why choosing fails:**
- **The bandit is paid for positives found, but F1 follows their variety (docs/11):**
  - identity_hate at 1,000 labels: the bandit finds 167.5 positives for F1 0.44; LTS-lite on MiniLM finds 152.6 for 0.47.
  - threat: query search on bge finds 218 for 0.37; LTS-lite on bge finds 114 for 0.48.
- **The default reward ("the 25-row batch has a positive") barely varies between encoders.** After the warm start, identity_hate batches average about 4 positives. Nearly every batch earns the reward whichever encoder picked it, which likely explains the near-even split across encoders. The round traces can confirm this.
- **The arms are too alike for about 37 rounds:** at the cluster level the encoders' positives overlap with Jaccard 0.70–0.78 (docs/10).

**Why combining can work:** at the query level, the three encoders retrieve largely different rows (top-1,000 Jaccard ≈ 0.25). Their union finds 63% more identity_hate positives than the best single encoder, and 20% more for threat (docs/10).

**Testing it beyond Jigsaw** (task R8, optional): a three-encoder warm start on Banking77 and Amazon. This needs the MiniLM and mpnet embeddings from the second job.

## 3. Tasks

Due is the day a task should finish. Each of the three lanes has one owner; Runs needs Torch HPC access.

**Runs**

| # | Task | Time | Waits on | Due |
|---|---|---|---|---|
| R1 | Free the overlay, then submit the bge job and the MiniLM + mpnet job (§4) | 10 min + queue (up to 10 h last time) | nothing | Wed Dec 2 |
| R2 | Commit and push the pending scripts, tests and docs | 15 min | nothing | Wed Dec 2 |
| R3 | Write 5 example sentences for each of the 5 predicates (Amazon "negative review" and the 4 Banking77 intents), phrased like real reviews and customer messages. Anyone can do this | 1 h | nothing | Thu Dec 3 |
| R4 | Derive the Amazon levels and run the tests | 30 min | R1 (bge) | Thu Dec 3 |
| R5 | Write the runner for the new datasets and save the sampled row ids. Methods: random, query search, LTS-lite cold and warm (1 vs 5 sentences), warm start + random rows, and the ceiling | 1 day | R3 (to run, not to code) | Thu Dec 3 |
| R6 | Smoke-test, then submit CPU jobs: Amazon (6 levels) and Banking77 (4 intents), 10 seeds, B = 100–1,000 | 2–4 h per job + queue | R4, R5 | Fri Dec 4 |
| R7 | Results tables with paired CIs; Chung check (a random sample at 50% comes close to the ceiling) | half day | R6 | Sat Dec 5 |
| R8 | Optional: combine test on the new datasets (three-encoder warm start) | half day + a run | R1 (second job), R5 | Sun Dec 6 |
| R9 | Optional: distinct kinds of positives on Jigsaw, from the other human labels | half day + a re-run that saves rows | R5 | Sun Dec 6 |

**Cost model and figures**

| # | Task | Time | Waits on | Due |
|---|---|---|---|---|
| C1 | Write the cost model: embedding, labels, sampling, training, inference, fallback. Take the price per label from Chung et al. and LTS | 2–3 h | nothing | Wed Dec 2 |
| C2 | Time LR training and proxy inference per budget on the Jigsaw embeddings | 2–3 h | nothing | Thu Dec 3 |
| C3 | Jigsaw cost table, and the labels needed to reach 90% of the ceiling, from the existing CSVs | half day | C1, C2 | Fri Dec 4 |
| C4 | Break-even share of positives from the Amazon levels, with one plot | 1 day | R7 | Sun Dec 6 |
| C5 | Final paper figures: F1 vs budget per dataset, break-even, choose vs combine | 1 day | C4 | Mon Dec 7 |

**Paper and slides**

| # | Task | Time | Waits on | Due |
|---|---|---|---|---|
| P1 | Outline, headline claim and figure list; check the course's format and length | 2 h | nothing | Wed Dec 2 |
| P2 | Intro, related work (docs/12 §6, docs/papers), setup and method | 1 day | P1 | Thu Dec 3 |
| P3 | Jigsaw results: encoders differ (RQ1), warm start + LTS-lite (RQ2), choose vs combine (RQ3, §2 above) | 1 day | P1 | Fri Dec 4 |
| P4 | New-dataset results and the cost section | 1 day | R7, C4 | Mon Dec 7 |
| P5 | Full draft; everyone reads and comments. No new experiments after this | evening | P2, P3, P4 | Mon Dec 7 |
| P6 | Slides | 1 day | C5, P5 | Tue Dec 8 |
| P7 | Revise the paper; check the README from a fresh clone (tests pass); final commit | 1 day | P5 | Wed Dec 9 |
| P8 | Rehearse the talk and submit | half day | P6, P7 | Thu Dec 10 |

**Critical path:** R1 → R4 → R6 → R7 → C4 → P4 → P5, then P6, P7 and P8 fill the last three days.
- The runner (R5) must be ready by the time R4 finishes.
- The paper (P1–P3) and the cost work (C1–C3) need no new runs, so they start today.

**What takes longest:**
- The paper: 4–5 days of one person, spread over the week.
- The cost model: about 2.5 days.
- The runner and runs: about 2 days plus queue time.
- The slides: 1 day.
- The queue waits: unknown. On Nov 19–20 the GPU tasks waited up to 10 hours.

## 4. Commands

**Embedding (R1).**
- First close every interactive session that has `/scratch/tjv235/neuro3.ext3` mounted without `:ro`, including a Claude Code session running inside one. Job 23766676 failed for that reason on Nov 19–20.
- Then, from a login node:

```bash
cd /scratch/tjv235/data-engineering/EmbedSeek
DATASETS="data/banking77 data/amazon_polarity/pct50" sbatch --array=1 scripts/hpc/embed.sbatch     # bge, needed for R4-R7
DATASETS="data/banking77 data/amazon_polarity/pct50" sbatch --array=0,2 scripts/hpc/embed.sbatch   # mpnet + MiniLM, only for R8
squeue -u $USER                                        # PD = waiting, R = running; gone = finished
tail -5 logs/embedseek-embed-<jobid>_1.out             # should end with timings, not FATAL
```

**After bge finishes (R4)**, inside the container (light CPU work):

```bash
.venv/bin/python -I scripts/derive_prevalence_levels.py data/amazon_polarity
.venv/bin/python -m pytest tests -q
```

**Fallback if the GPU job has not started by Thu Dec 3 noon:**
- Embed with MiniLM on CPU nodes instead, and use MiniLM as the proxy embedding for the new datasets.
- `cpu.sbatch` also mounts the overlay read-only, so the same rule about sessions applies.
- The run time is an estimate: minutes for Banking77, roughly an hour for Amazon. If a job hits the 2 h limit, resubmit with a longer `--time` if the partition allows it.

```bash
for d in data/banking77 data/amazon_polarity/pct50; do
  sbatch scripts/hpc/cpu.sbatch scripts/embed.py $d/splits $d/emb sentence-transformers/all-MiniLM-L6-v2 128
done
```

## 5. If something slips

- **The overlay error again:** a session still has the overlay open read-write. Close it and resubmit.
- **The runs are too slow:** cut to 5 seeds, or to the 50, 5, 1 and 0.1% levels.
- **The break-even is not ready by Mon Dec 7:** the E finding becomes the Jigsaw cost table.
  - On threat, random sampling with 1,000 labels (F1 0.29) loses to warm-start LTS-lite with 100 (0.41).
  - The sampler costs 6–21 s of CPU per 1,000-label run.
- **The freeze:** no new experiments after Mon Dec 7. Tue–Thu is for revising, slides and rehearsal.

## 6. Questions for the group (Dec 2)

- Who owns each lane?
- Keep the four Banking77 intents? They are `card_arrival`, `pending_card_payment`, `transfer_not_received_by_recipient` and `wrong_exchange_rate_for_cash_withdrawal`.
- What are the paper's format and length, and how long is the talk?
- Who writes the 25 example sentences, and who checks them?
