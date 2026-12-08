"""Build frozen splits for Amazon Polarity at controlled shares of positives (Chung et al. reproduction).

Predicate: "the review is negative" (column `negative`; label 0 in the source). The source (the MTEB test
split, 400K reviews) is balanced, so removing positives sets any share we want.

1. Deduplicate on normalized text, then split 50% pool / 15% val / 35% test, stratified on the label.
   This is pct50/ (50% positives, Chung et al.'s setting). It is the only level that gets embedded.
2. For each share p in {20, 5, 1, 0.5, 0.1}%: keep every non-matching row of a split and the first
   k = round(p / (1 - p) * non-matching rows) of its positives, in one fixed random order per split.
   The levels share all negatives and are nested: a positive kept at 0.1% is kept at every higher share.
   Splits are fixed before positives are removed, as the proposal requires. Each level's parquet has a
   `src_row` column, the row of the pct50 split to take its embedding from
   (scripts/derive_prevalence_levels.py, after the embedding job).

Usage: python -I scripts/make_splits_amazon.py data/amazon_polarity/raw data/amazon_polarity
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_FRAC, TEST_FRAC = 0.15, 0.35
LEVELS = {"pct20": 0.20, "pct5": 0.05, "pct1": 0.01, "pct0.5": 0.005, "pct0.1": 0.001}
SPLITS = ("pool", "val", "test")


def fingerprint(ids: pd.Series) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


raw, root = Path(sys.argv[1]), Path(sys.argv[2])
df = pd.read_parquet(raw / "test.parquet")
df = df.assign(id=[f"ap-{i}" for i in range(len(df))], negative=(df.label == 0).astype("int8"))
base = {"source": "mteb/amazon_polarity (test split)", "rows_raw": len(df), "text_col": "text",
        "labels": ["negative"], "report_labels": ["negative"]}

df["_norm"] = df.text.str.lower().str.split().str.join(" ")
base["dup_groups_with_label_conflict"] = int((df.groupby("_norm").negative.nunique() > 1).sum())
df = df.drop_duplicates("_norm", keep="first").reset_index(drop=True)
base["rows_after_dedup"] = len(df)

rest, test = train_test_split(df, test_size=TEST_FRAC, stratify=df.negative, random_state=SEED)
pool, val = train_test_split(rest, test_size=VAL_FRAC / (1 - TEST_FRAC), stratify=rest.negative, random_state=SEED)
full = {s: part[["id", "text", "negative"]].reset_index(drop=True) for s, part in zip(SPLITS, (pool, val, test))}

rng = np.random.default_rng(SEED)
order = {s: rng.permutation(np.flatnonzero(full[s].negative.to_numpy() == 1)) for s in SPLITS}  # positives, kept in this order

for level, p in {"pct50": None, **LEVELS}.items():
    out = root / level / "splits"
    out.mkdir(parents=True, exist_ok=True)
    stats = {**base, "level": level, "target_share": 0.5 if p is None else p}
    if p is not None:
        stats["src_level"] = "pct50"
    for s in SPLITS:
        f = full[s]
        if p is None:
            part = f
        else:
            neg_rows = np.flatnonzero(f.negative.to_numpy() == 0)
            k = int(round(p / (1 - p) * len(neg_rows)))
            assert k <= len(order[s]), f"{level}/{s}: needs {k} positives, has {len(order[s])}"
            rows = np.sort(np.concatenate([neg_rows, order[s][:k]]))   # keep pct50's row order
            part = f.iloc[rows].assign(src_row=rows.astype(np.int64)).reset_index(drop=True)
        part.to_parquet(out / f"{s}.parquet", index=False)
        stats[s] = {"rows": len(part), "negative": int(part.negative.sum()),
                    "share": round(float(part.negative.mean()), 5), "ids_sha256": fingerprint(part.id)}
    (out / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(level, {s: (stats[s]["rows"], stats[s]["negative"], stats[s]["share"]) for s in SPLITS}, flush=True)
