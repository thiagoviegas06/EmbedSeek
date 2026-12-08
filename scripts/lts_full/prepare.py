"""Inputs for running the original LTS code (VIDA-NYU/LTS) on Jigsaw, with and without our warm start.

Runs in OUR environment (needs embedseek + sentence-transformers). Writes to <out> (default
/scratch/$USER/lts_full/jigsaw), outside the repo:
- pool.csv          id (= pool row index), title (= comment_text), one 0/1 column per predicate.
                    LTS samples from it; the label column is read only for rows a sampler has picked
                    (LTS's own "-labeling file" mode), i.e. the human labels stand in for GPT, as in all our runs.
- val_<label>.csv   title, label: every val positive + random val negatives, 2,000 rows (seed 0). LTS picks its
                    reward on a small gold set (~500 ads in the paper); the full 15,929-row val split with 47
                    threats would make BERT evaluation 8x slower and LTS's weighted-F1 reward nearly constant.
- test.csv          id, title, one column per predicate: the full test split, for the final BERT F1.
- warm_<label>.npy  the 200 pool rows nearest (bge cosine) to the main example sentence: the warm start's
                    first batch, one LTS batch in size (same sentence and encoder as our Jigsaw warm start).

Usage: python -I scripts/lts_full/prepare.py [out_dir]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from embedseek.data import load_split
from embedseek.samplers import query_seeded

DATA = Path("data/jigsaw")
MAIN = "bge-base-en-v1.5"
LABELS = ["threat", "identity_hate"]
SENTENCE = {   # the main sentences of our Jigsaw runs (scripts/run_bandit.py)
    "threat": "I am going to find you and kill you.",
    "identity_hate": "people of your race and religion are disgusting and should all be gone",
}
WARM, N_VAL = 200, 2000

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(f"/scratch/{os.environ['USER']}/lts_full/jigsaw")
out.mkdir(parents=True, exist_ok=True)

pool, val, test = (load_split(DATA, s, MAIN) for s in ("pool", "val", "test"))
p = pool.df.reset_index(drop=True)
pd.DataFrame({"id": np.arange(len(p)), "title": p.comment_text, **{l: p[l].astype(int) for l in LABELS}}) \
  .to_csv(out / "pool.csv", index=False)
t = test.df.reset_index(drop=True)
pd.DataFrame({"id": np.arange(len(t)), "title": t.comment_text, **{l: t[l].astype(int) for l in LABELS}}) \
  .to_csv(out / "test.csv", index=False)

rng = np.random.default_rng(0)
encoder = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")
for label in LABELS:
    y = val.df[label].to_numpy()
    pos = np.flatnonzero(y == 1)
    neg = rng.choice(np.flatnonzero(y == 0), N_VAL - len(pos), replace=False)
    idx = rng.permutation(np.concatenate([pos, neg]))
    pd.DataFrame({"title": val.df.comment_text.to_numpy()[idx], "label": y[idx].astype(int)}) \
      .to_csv(out / f"val_{label}.csv", index=False)
    q = encoder.encode([SENTENCE[label]], normalize_embeddings=True).astype(np.float32)[0]
    warm = query_seeded(pool.emb, q, WARM)
    np.save(out / f"warm_{label}.npy", np.asarray(warm, dtype=np.int64))
    print(f"{label}: val {len(idx)} rows ({len(pos)} positives); warm start {WARM} rows with "
          f"{int(pool.df[label].to_numpy()[warm].sum())} positives")
print(f"wrote {out}")
