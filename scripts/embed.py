"""Embed every split with one sentence-transformers model and cache the vectors.

Writes <out>/<model_slug>/{pool,val,test}.npy (float16, L2-normalized) and meta.json
with wall-clock time per split (C_embed) and the share of texts truncated by max_seq_length.

Usage: python -I scripts/embed.py data/jigsaw/splits data/jigsaw/emb sentence-transformers/all-MiniLM-L6-v2 [batch_size] [max_seq_length]

The text column and report labels come from splits/split_stats.json (`text_col`, `report_labels`), with
Jigsaw's defaults (comment_text; threat, identity_hate) when absent.

Uses CUDA if available (HPC), else Apple MPS, else CPU. Keep batch_size small (32-64) on a laptop:
large batches x long sequences exhaust unified memory and slow encoding by ~100x.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

splits, out_root, model_name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
batch_size = int(sys.argv[4]) if len(sys.argv) > 4 else 256
max_seq_length = int(sys.argv[5]) if len(sys.argv) > 5 else None  # default: the model's own limit

# Text column and the labels whose truncation rate meta.json reports; Jigsaw's split_stats.json predates both keys.
stats = json.loads((splits / "split_stats.json").read_text())
text_col = stats.get("text_col", "comment_text")
report_labels = stats.get("report_labels", ["threat", "identity_hate"])

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer(model_name, device=device)
if max_seq_length:
    model.max_seq_length = max_seq_length
out = out_root / model_name.split("/")[-1]
out.mkdir(parents=True, exist_ok=True)

meta = {"model": model_name, "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "batch_size": batch_size, "dim": model.get_embedding_dimension(),
        "max_seq_length": model.max_seq_length, "splits": {}}

for name in ["pool", "val", "test"]:
    df = pd.read_parquet(splits / f"{name}.parquet")
    texts = df[text_col].tolist()

    n_tokens = np.array([len(ids) for ids in model.tokenizer(texts, add_special_tokens=True)["input_ids"]])
    truncated = n_tokens > model.max_seq_length

    t0 = time.perf_counter()
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True)
    secs = time.perf_counter() - t0

    np.save(out / f"{name}.npy", emb.astype(np.float16))
    meta["splits"][name] = {
        "rows": len(texts), "seconds": round(secs, 1),
        "truncated_frac": round(float(truncated.mean()), 4),
        **{f"truncated_frac_{l}": round(float(truncated[df[l].values == 1].mean()), 4) for l in report_labels},
    }
    print(name, meta["splits"][name], flush=True)

(out / "meta.json").write_text(json.dumps(meta, indent=2))
