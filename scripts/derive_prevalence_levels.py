"""Slice pct50's embeddings into every lower-share Amazon Polarity level, without re-embedding.

Each level built by make_splits_amazon.py has a `src_row` column: its row in the pct50 split. For every
model embedded under <root>/pct50/emb/, this writes <level>/emb/<model>/{pool,val,test}.npy = those rows,
and a meta.json whose seconds are pct50's prorated by row count (the cost of embedding that smaller table).

Usage: python -I scripts/derive_prevalence_levels.py data/amazon_polarity
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("pool", "val", "test")

root = Path(sys.argv[1])
src = root / "pct50" / "emb"
models = sorted(p.name for p in src.iterdir() if (p / "meta.json").exists())
assert models, f"no embedded models under {src}"

for level in sorted(p.parent.parent.name for p in root.glob("*/splits/split_stats.json")):
    stats = json.loads((root / level / "splits" / "split_stats.json").read_text())
    if stats.get("src_level") != "pct50":
        continue
    for model in models:
        meta = json.loads((src / model / "meta.json").read_text())
        out = root / level / "emb" / model
        out.mkdir(parents=True, exist_ok=True)
        meta["derived_from"] = f"pct50 rows (src_row); seconds prorated by row count"
        for s in SPLITS:
            rows = pd.read_parquet(root / level / "splits" / f"{s}.parquet", columns=["src_row"]).src_row.to_numpy()
            full = np.load(src / model / f"{s}.npy", mmap_mode="r")
            np.save(out / f"{s}.npy", np.asarray(full[rows]))
            m = meta["splits"][s]
            m["seconds"] = round(m["seconds"] * len(rows) / m["rows"], 1)
            m["rows"] = len(rows)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{level}/{model}: " + ", ".join(f"{s} {meta['splits'][s]['rows']}" for s in SPLITS), flush=True)
