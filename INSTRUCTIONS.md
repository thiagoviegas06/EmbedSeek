# How to run EmbedSeek

Two ways to check our results:

- **Path A, about 5 minutes, no data needed:** rebuild every table and figure in the paper from the result files committed in `results/`.
- **Path B, about a day of compute:** rebuild everything from the raw datasets: splits, embeddings, every experiment, then Path A.

The findings and what they mean are in [README.md](README.md). The paper is [paper/main.tex](paper/main.tex).

Every command below runs from the repository root.

---

## 0. Setup

Requires Python ≥ 3.11. A GPU is needed only to compute embeddings (Path B, step 3) and for the optional LTS comparison (§4). Everything else runs on CPU.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m pytest tests -q
```

Without `data/`, the tests that read data or embeddings skip, and the rest pass. With all of `data/` built (Path B), we get 118 passed in about 4 minutes.

---

## Path A: rebuild the paper's tables and figures from the committed results

```bash
# New datasets (Banking77, Amazon Polarity): tables printed as markdown, plus summary CSVs
.venv/bin/python -I scripts/summarize_new_datasets.py                          # main example sentences
.venv/bin/python -I scripts/summarize_new_datasets.py results/sentences_claude  # second sentence set
.venv/bin/python -I scripts/compare_sentence_sets.py                           # robustness check

# Cost model (Jigsaw)
.venv/bin/python -I scripts/cost_table.py bge-base-en-v1.5

# Figures
.venv/bin/python -I scripts/make_figures.py         # paper/figures/fig_budget.pdf, fig_breakeven.pdf
.venv/bin/python -I scripts/plot_paper_figures.py   # results/figures/paper_choose_vs_combine.png
```

**Compile the paper:** upload the `paper/` folder to Overleaf and compile `main.tex`. Overleaf has the ACM class `acmart`. Without `acmart` installed, `bash paper/make_preview.sh` builds a close stand-in at `paper/preview/main_preview.pdf`.

### Where each number in the paper comes from

| Paper section | Script that produced it | Result file |
|---|---|---|
| Datasets table | `make_splits*.py` | `data/*/splits/split_stats.json` |
| Jigsaw: methods and the warm start (Tables 2–3) | `run_bandit.py` | `results/bandit_<proxy>.csv`, `results/bandit_pairs_<proxy>.csv` |
| RQ1: do encoders find different positives | `encoder_diagnostics.py` | `results/encoder_diagnostics.csv` |
| RQ2: query wording (179 vs 8 threats) | `run_baselines.py` | `results/baselines_all-MiniLM-L6-v2.csv` |
| RQ3: choose vs combine encoders; five sentences vs one | `run_warm_start.py` | `results/warm_start_<proxy>.csv`, `results/warm_start_pairs_<proxy>.csv` |
| Banking77 and Amazon, break-even table | `run_new_datasets.py`, then `summarize_new_datasets.py` | `results/new_*.csv` |
| Robustness to the example sentences | the same, with `--sentences sentences/example_sentences_claude.md` | `results/sentences_claude/`, `results/sentence_set_agreement_*.csv` |
| Cost model | `time_proxy.py`, `export_embedding_costs.py`, `cost_table.py` | `results/proxy_costs.csv`, `results/embedding_costs.csv`, `results/cost_table_jigsaw_*.csv`, `results/labels_to_target_jigsaw_*.csv` |

`<proxy>` is `bge-base-en-v1.5` (main results) or `all-MiniLM-L6-v2` (robustness check). Files named `*_pairs_*` hold paired differences between methods, with 95% confidence intervals over test rows and seeds.

---

## Path B: rebuild everything from the raw data

### 1. Download the raw data (about 300 MB)

```bash
# Jigsaw Toxic Comments (ungated mirror of the Kaggle competition)
mkdir -p data/jigsaw/raw
for f in train.csv test.csv test_labels.csv; do
  curl -L -o data/jigsaw/raw/$f \
    "https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge/resolve/main/$f"
done

# Banking77 and Amazon Polarity (MTEB versions)
mkdir -p data/banking77/raw data/amazon_polarity/raw
for s in train test; do
  curl -L -o data/banking77/raw/$s.parquet \
    "https://huggingface.co/datasets/mteb/banking77/resolve/main/data/$s-00000-of-00001.parquet"
done
curl -L -o data/amazon_polarity/raw/test.parquet \
  "https://huggingface.co/datasets/mteb/amazon_polarity/resolve/main/data/test-00000-of-00001.parquet"
```

### 2. Build the frozen splits (CPU, a few minutes)

```bash
.venv/bin/python -I scripts/make_splits.py data/jigsaw/raw data/jigsaw/splits
.venv/bin/python -I scripts/make_splits_banking77.py data/banking77/raw data/banking77/splits
.venv/bin/python -I scripts/make_splits_amazon.py data/amazon_polarity/raw data/amazon_polarity
.venv/bin/python -I scripts/hpc/verify_splits.py data/jigsaw/splits   # must match the splits we used
```

The splits are seeded and deterministic. Each `split_stats.json` records a fingerprint of every split's row order, and the tests check it. Embeddings are row-aligned, so a split that doesn't match would invalidate everything after it.

### 3. Embed every split with three encoders (GPU)

Encoders: `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`, `BAAI/bge-base-en-v1.5`. On one A100, the Jigsaw pool takes 47–225 s per encoder.

```bash
for m in sentence-transformers/all-MiniLM-L6-v2 sentence-transformers/all-mpnet-base-v2 BAAI/bge-base-en-v1.5; do
  for d in data/jigsaw data/banking77 data/amazon_polarity/pct50; do
    .venv/bin/python -I scripts/embed.py $d/splits $d/emb $m 128
  done
done
# The lower Amazon levels (20% ... 0.1% positives) reuse pct50's vectors: no re-embedding needed
.venv/bin/python -I scripts/derive_prevalence_levels.py data/amazon_polarity
.venv/bin/python -I scripts/export_embedding_costs.py
```

### 4. Run the experiments (CPU)

Times below are on 8 CPUs. Each script writes its CSVs to `results/` and overwrites the committed ones.

| Step | Command | Time |
|---|---|---|
| Baselines (MiniLM): ceiling, random, query search | `.venv/bin/python -I scripts/run_baselines.py data/jigsaw all-MiniLM-L6-v2 sentence-transformers/all-MiniLM-L6-v2` | minutes |
| Encoder diagnostics (RQ1) | `.venv/bin/python -I scripts/encoder_diagnostics.py data/jigsaw` | 3 min |
| Main Jigsaw experiment: warm start, LTS-lite, two-level bandit | `.venv/bin/python -I scripts/run_bandit.py data/jigsaw bge-base-en-v1.5 all-MiniLM-L6-v2` | about 35 min per proxy |
| Five sentences vs one, one vs three encoders | `.venv/bin/python -I scripts/run_warm_start.py data/jigsaw bge-base-en-v1.5 all-MiniLM-L6-v2` | about 1 h |
| Banking77 | `.venv/bin/python -I scripts/run_new_datasets.py data/banking77 --combine` | under 30 min |
| Amazon, one call per level (`pct50 pct20 pct5 pct1 pct0.5 pct0.1`) | `.venv/bin/python -I scripts/run_new_datasets.py data/amazon_polarity/pct5 --combine` | 12–25 min each; needs about 16 GB RAM (pct50 more) |
| Second sentence set | the two lines above with `--sentences sentences/example_sentences_claude.md --out results/sentences_claude` | same |
| Proxy timings for the cost model | `.venv/bin/python -I scripts/time_proxy.py` | minutes |

Then run Path A.

**Known issue:** on Amazon pct50 (200K rows), the multi-threaded BLAS in the logistic-regression fit segfaulted twice on our cluster. Single-threaded works: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -I scripts/run_new_datasets.py data/amazon_polarity/pct50 --combine`.

**Rules the code enforces, and the tests check:**
- Samplers see a label only after requesting it.
- The decision threshold is chosen on validation, never on test.
- Every stochastic method runs with seeds 0–9.

---

## On a Slurm cluster (how we ran it, on NYU Torch)

`scripts/hpc/` wraps the steps above for Slurm. The account, partition and container image in the `#SBATCH` lines are NYU-specific; edit them for another cluster.

```bash
bash scripts/hpc/setup_env.sh                       # build .venv, run the tests
mkdir -p logs
sbatch scripts/hpc/embed.sbatch                     # step 3: one GPU array task per encoder
DATASETS="data/banking77 data/amazon_polarity/pct50" sbatch scripts/hpc/embed.sbatch
sbatch scripts/hpc/cpu.sbatch scripts/run_bandit.py data/jigsaw bge-base-en-v1.5   # any step-4 script
THREADS=1 sbatch --time=04:00:00 scripts/hpc/cpu.sbatch scripts/run_new_datasets.py data/amazon_polarity/pct50 --combine
```

---

## Optional: the original LTS code, with and without our warm start

This step compares against the full method of Barbosa et al. (LTS), not our LTS-lite re-implementation. LTS fine-tunes BERT on 10 rounds of 200 labels, with clusters from LDA topics. It runs on Jigsaw, threat and identity_hate, 5 seeds each, either plain or with our warm start as round 1. It needs a GPU: 20 runs of about 1–1.5 h on an A100.

LTS has no license, so it is not included here. Clone it and give it its own environment, with the versions LTS pins:

```bash
git clone https://github.com/VIDA-NYU/LTS /path/to/third_party/LTS   # we used commit 7dcd584
python3.12 -m venv /path/to/third_party/lts_venv
/path/to/third_party/lts_venv/bin/pip install torch==2.2.0 transformers==4.57.1 accelerate==1.11.0 \
  datasets==2.11.0 gensim==4.3.2 nltk==3.8.1 numpy==1.26.4 scipy==1.12.0 pandas==2.1.4 \
  scikit-learn==1.3.2 pyarrow==16.1.0

.venv/bin/python -I scripts/lts_full/prepare.py /path/to/lts_full/jigsaw   # LTS's inputs, from our splits
sbatch scripts/hpc/lts_full.sbatch                  # 20 GPU runs; paths at the top of the script
.venv/bin/python -I scripts/lts_full/evaluate.py /path/to/lts_full/runs   # -> results/lts_full_*.csv
```

The header of `scripts/lts_full/run_lts.py` lists every way our runs differ from LTS's own script.

---

## Repository layout

```
README.md, INSTRUCTIONS.md   context and findings; how to run
pyproject.toml, requirements.txt
src/embedseek/               the library
  data.py                    load frozen splits and cached embeddings; k-means clusters
  samplers.py                random, query search, multi-sentence warm start, LTS-lite, two-level bandit
  proxy.py                   the shared proxy (logistic regression, threshold on val), bootstrap CIs
  cost.py                    cost model for one filter query
  sentences.py               read the example sentences
sentences/                   example sentences for the warm start (main set + second set)
scripts/                     every entry point above; hpc/ = Slurm wrappers; lts_full/ = the LTS comparison
tests/                       pytest suite: leakage, data integrity, sampler correctness
results/                     every result CSV (committed); samples/ = which rows each run labeled
paper/                       main.tex, refs.bib, figures/
data/                        not committed; rebuilt by Path B
```
