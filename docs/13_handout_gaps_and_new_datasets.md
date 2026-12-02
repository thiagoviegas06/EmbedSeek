# Handout check, new datasets and plan to Dec 10 (2026-11-19)

**Update 2026-12-02:** the plan (§3), schedule (§4) and open decisions (§5) are superseded by [docs/14](14_final_week_plan.md). Decided: B is the main direction and E gets one finding; RQ3 is reframed as "combine, don't choose"; the bandit follow-ups and the LLM work are cut.

**Summary:** we checked the project against the course handout (Project 6 in `Final Projects Ideas-Fall-2026.pdf`). The Direction B work on Jigsaw is solid, but the project falls short in two places.
- **Datasets:** the handout requires three, and we have one.
- **Direction E (the cost model):** barely started.

Two new datasets are now split and ready to embed:
- **Amazon Polarity** at controlled shares of positives: the Chung et al. reproduction, and the share-of-positives axis for E.
- **Banking77:** nuanced predicates.

The plan below drops some docs/11–12 follow-ups to make room.

**Directions:**
- **Assumed:** **B (finding positives cheaply)** as the main question, plus **E (the cost model)**. The proposal's abstract names B; RQ4 and its cost formula are E.
- **To confirm with the team.**

## 1. Against the handout

| Handout asks for | Status (2026-11-19) |
|---|---|
| **3+ datasets:** one reproducing Chung et al., one naturally rare, one with a nuanced predicate, all with human labels | ⚠️ Jigsaw (naturally rare) is done. Amazon Polarity (Chung) and Banking77 (nuanced) are split and waiting for embeddings (§2) |
| **B:** LTS-style cluster bandit with an LR proxy in the loop | ✅ LTS-lite and the two-level bandit (docs/11) |
| **B:** "seeding the search with the embedding of the query prompt itself" | ✅ The warm start (docs/11, docs/12). It is on the handout's idea list, so the contribution is the evidence, not the idea (docs/12 §6) |
| **B:** similarity search around positives found so far (SEALS, AnchorAL) | ❌ Proposal sampler (d); not built |
| **B:** have an LLM write synthetic positives or keyword rules to start the search | ❌ Same as docs/12's "LLM-generated sentences" |
| **B metrics:** positives found per LLM label; final F1 on gold labels | ✅ With paired CIs over test rows and 10 seeds |
| **B metric:** how many distinct kinds of positives are found | ⚠️ Only `pos_spread`, an embedding distance. The proposal said not to rely on a sampler-dependent embedding alone |
| **E:** every cost (embedding, LLM labels, sampling, training, inference, fallback) | ⚠️ Embedding seconds (`meta.json`) and sampling seconds (`sample_secs`) are recorded. Training and inference times, price per label and fallback cost are not |
| **E:** when an expensive sampler pays for itself; break-even in table size and share of positives | ❌ Needs the Amazon levels (§2) |
| Short paper with a clear claim | ⚠️ The claim exists but rests on one dataset and two predicates |

**Also promised in our proposal, not done:**
- A bounded labeling run with a real LLM (agreement with human labels).
- PCA/UMAP figures.

**Already true and worth reporting:** a whole 1,000-label LTS-lite run takes 6–21 s on 8 CPUs (`sample_secs`, bandit runs), against a BERT retrain per round in LTS. That is the handout's "LTS-quality proxies at query-engine speed" question.

**Evidence for E already in hand** (bge proxy):
- **threat:** random sampling at 1,000 labels (F1 0.29) still trails warm-start LTS-lite at 100 labels (0.41).
- **identity_hate:** random catches up by 1,000 labels (0.40 against 0.42).

## 2. New datasets (splits built 2026-11-19)

| Dataset | Handout role | Predicate(s) | Pool / val / test rows | Positives |
|---|---|---|---|---|
| Jigsaw (existing) | Naturally rare | threat, identity_hate | 143,354 / 15,929 / 63,939 | 0.30%, 0.88% |
| **Amazon Polarity** | Reproduce Chung et al.; set the share of positives | "the review is negative" | pct50: 199,997 / 60,000 / 139,999 | 50, 20, 5, 1, 0.5, 0.1% |
| **Banking77** | Nuanced predicate | one intent vs the rest (4 proposed) | 7,836 / 1,960 / 3,266 | ≈ 1.5% each |

### Amazon Polarity

- **Source:** `mteb/amazon_polarity`, test split (400K reviews, exactly balanced, median 70 words). Chung et al. used this MTEB set.
- **Splits:**
  - Deduplicated (4 rows removed), then split 50 / 15 / 35% stratified on the label, *before* any positives are removed, as the proposal requires.
  - `pct50` is Chung's balanced setting. Each lower level keeps every non-matching review and a fixed random subset of the positives, so the levels share all negatives and are nested.
  - Built by `scripts/make_splits_amazon.py`.

| Level | Pool rows | Pool positives | Val positives | Test positives |
|---|---|---|---|---|
| pct50 | 199,997 | 99,998 | 30,000 | 69,999 |
| pct20 | 124,999 | 25,000 | 7,500 | 17,500 |
| pct5 | 105,262 | 5,263 | 1,579 | 3,684 |
| pct1 | 101,009 | 1,010 | 303 | 707 |
| pct0.5 | 100,502 | 503 | 151 | 352 |
| pct0.1 | 100,099 | 100 | 30 | 70 |

- **Embeddings:** only `pct50` is embedded. `scripts/derive_prevalence_levels.py` slices each lower level's embeddings from it, using a `src_row` column in the level's splits. It prorates embedding seconds by row count, so the cost model sees the cost of embedding that table.
- **Disk:** about 1.5 GB for pct50 and 4 GB for the derived levels (three encoders, float16).
- **Caveat:** at pct0.1, val has only 30 positives, so the threshold will be noisy (Jigsaw threat val: 47).

### Banking77

- **Source:** `mteb/banking77`. Short customer questions to a bank (median 10 words), 77 intents with 75–227 rows each.
- **Splits:**
  - Train and test merged (13,069 rows, 7 duplicates removed, no label conflicts), then re-split 60 / 15 / 25% stratified on the intent.
  - The official test set has 40 rows per intent, so its shares would not match the pool. The re-split keeps every intent's share equal across splits.
  - Built by `scripts/make_splits_banking77.py`.
- **Every intent has its own 0/1 column,** so the predicate is chosen at run time.

**Proposed predicates:** at least 190 rows each (48–53 test positives), each with close sibling intents, which makes it a fine distinction with exclusions.

| Predicate | Pool / val / test positives | Sibling intents (hard negatives) |
|---|---|---|
| `card_arrival` | 116 / 29 / 48 | card_delivery_estimate, order_physical_card, get_physical_card |
| `pending_card_payment` | 118 / 30 / 50 | declined_card_payment, card_payment_not_recognised, reverted_card_payment? |
| `transfer_not_received_by_recipient` | 125 / 32 / 53 | pending_transfer, failed_transfer, balance_not_updated_after_bank_transfer |
| `wrong_exchange_rate_for_cash_withdrawal` | 122 / 30 / 51 | card_payment_wrong_exchange_rate, exchange_rate, exchange_charge |

**Caveats:**
- The pool is small (7,836 rows), so B = 1,000 labels is 13% of it. Budgets of 25–250 are probably more informative.
- With about 50 test positives per predicate, the F1 CIs will be wide. Averaging over four predicates helps.

### Not used

**BEIR:** SciFact has about 1.1 relevant documents per query, too few to train a proxy. Unjudged documents are not safe negatives either.

### Pipeline changes

- `scripts/embed.py` takes the text column and the labels it reports from `split_stats.json` (`text_col`, `report_labels`). Jigsaw's file has neither, so it keeps its old behaviour.
- `scripts/hpc/embed.sbatch` takes `DATASETS="dir1 dir2"` (default `data/jigsaw`).
- `tests/test_datasets.py` adds 21 tests on the splits:
  - IDs disjoint and no shared text across splits.
  - Counts match `split_stats.json`, and val/test prevalence matches pool.
  - Levels are nested and on target.

  Once embeddings exist, more tests check that rows are aligned and normalized, that derived levels are exact slices of pct50, and that cached MiniLM vectors match a fresh encoding.

## 3. Plan, in priority order

1. **Run the new datasets** with fewer methods:
   - **Methods:** random, query search, and LTS-lite in bge with and without the warm start (1 sentence vs 5, 1 encoder vs 3). Add warm start + random rows, and the ceiling.
   - **Skip:** the bandit variants.
   - **Example sentences:** each predicate needs one plus four variants, hand-written, comment-like (or here, customer-question-like and review-like).
   - **Reproduction check at pct50:** a random sample of 200–1,000 labels should give a proxy near the ceiling, Chung et al.'s headline result.
2. **The cost model (E):**
   - **Costs:** time training and inference, and assume a price per LLM label (cite Chung et al. and LTS).
   - **Label efficiency:** report the labels needed to reach 90% of the ceiling.
   - **Break-even:** across the share of positives with the Amazon levels. Across table size on paper, since embedding and inference grow with the number of rows and labels do not.
   - **Extra encoders vs more labels:** whether embedding with an extra encoder (47–225 GPU-seconds per 143K rows) pays off against spending the same on labels.
   - **Screening sweep** (docs/07 Idea 2), if time allows.
3. **Distinct kinds of positives:**
   - Have the runners save the sampled row indices; runs are deterministic on the cached clusters, so re-running reproduces them.
   - For Jigsaw, define kinds by the other human labels (is a threat also obscene, an insult, identity_hate?). That is independent of any embedding.
   - Add a manual look at a few samples.
4. **Search around positives already found** (SEALS/AnchorAL style), as a follower after the warm start. Promised in the proposal and listed in the handout.
5. **If time: an LLM in the loop.** Either LLM-written example sentences or about 1,000 labels from a real LLM. Needs an API key and a budget.
6. **Per-sentence positive counts** for the Jigsaw warm start (docs/12 §5): about an hour.

**Dropped or deferred from docs/11–12:** the third Jigsaw predicate (the new datasets give more room to improve), the mixed warm start, and varied picks inside clusters.

## 4. Schedule

| When | Work |
|---|---|
| Week of Nov 19 | Embed the new datasets; derive the Amazon levels; write example sentences; run item 1; save sampled indices (item 3) |
| Week of Nov 25 | Cost model (item 2); search around found positives (item 4); kinds of positives (item 3) |
| Week of Dec 2 | Write-up and presentation (due Dec 10) |

With three people, one per area works: datasets and runs, cost model, samplers.

## 5. Open decisions for the team

- **Directions:** confirm B + E.
- **Banking77 predicates:** confirm the four above, or pick others. The splits hold all 77 intents.
- **Proxy embedding** for the new datasets: bge only (half the CPU time), or bge and MiniLM as on Jigsaw.
- **An LLM in the loop:** whether to do it, and with which model and budget.
- **Owners:** who takes which area.
