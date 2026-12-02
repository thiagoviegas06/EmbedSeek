# Datasets

| Dataset | Role | Predicates | Access | Status |
|---|---|---|---|---|
| Jigsaw Toxic Comments | Naturally rare classes, human labels | `threat` (0.30%), `identity_hate` (0.88%), `severe_toxic` (1.0%) | HF mirror `thesofakillers/jigsaw-toxic-comment-classification-challenge` (ungated; original is Kaggle) | **Downloaded** to `data/jigsaw/raw/` |
| Amazon Polarity (MTEB) | Reproduce Chung et al.; controlled pools at 50/20/5/1/0.5/0.1% positives | `negative` ("the review is negative") | HF `mteb/amazon_polarity`, test split (400K reviews) | **Split** 2026-11-19 (`scripts/make_splits_amazon.py` → `data/amazon_polarity/pct*/`); embedding next |
| Banking77 (MTEB) | Nuanced predicates: one intent vs close sibling intents | One 0/1 column per intent; proposed: `card_arrival`, `pending_card_payment`, `transfer_not_received_by_recipient`, `wrong_exchange_rate_for_cash_withdrawal` | HF `mteb/banking77`, train + test (13K) | **Split** 2026-11-19 (`scripts/make_splits_banking77.py` → `data/banking77/`); embedding next |
| ~~BEIR (SciFact or FiQA)~~ | Dropped 2026-11-19: about one relevant document per query is too few positives to train a proxy, and unjudged documents are not safe negatives | | | Not used |

Details, split sizes and positive counts: [13_handout_gaps_and_new_datasets.md](13_handout_gaps_and_new_datasets.md) §2.

## Rules from the proposal
- Splits (pool / validation / test) are fixed **before** changing class prevalence.
- Same candidate pool and label oracle for all samplers; 10 seeds.
- BEIR: use official judgments; unjudged docs are **not** automatic negatives. If negatives aren't defensible, report as acquisition-only.
- Report exact positive counts and uncertainty, especially at 0.1%.

## Rebuilding the new datasets

```bash
mkdir -p data/banking77/raw data/amazon_polarity/raw
for s in train test; do curl -L -o data/banking77/raw/$s.parquet \
  "https://huggingface.co/datasets/mteb/banking77/resolve/main/data/$s-00000-of-00001.parquet"; done
curl -L -o data/amazon_polarity/raw/test.parquet \
  "https://huggingface.co/datasets/mteb/amazon_polarity/resolve/main/data/test-00000-of-00001.parquet"
python -I scripts/make_splits_banking77.py data/banking77/raw data/banking77/splits
python -I scripts/make_splits_amazon.py data/amazon_polarity/raw data/amazon_polarity
```

Each `split_stats.json` records a 16-character fingerprint of every split's ordered ids (`ids_sha256`). A rebuild must reproduce them, because embeddings are row-aligned.
