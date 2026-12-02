"""Build frozen pool / val / test splits for Banking77 (77 fine-grained banking intents; nuanced predicates).

- Merges the official train and test files (13,069 rows) and deduplicates on normalized text.
- Re-splits stratified on the intent: 60% pool, 15% val, 25% test. The official test set is balanced
  (40 rows per intent), so its prevalence would not match the pool's; re-splitting keeps every intent's
  share equal across splits, as Jigsaw's val does.
- One 0/1 column per intent, so any intent is a one-vs-rest predicate (0.6-1.7% positives). Many intents
  have close siblings (card_arrival vs card_delivery_estimate), which makes them fine distinctions.

Usage: python -I scripts/make_splits_banking77.py data/banking77/raw data/banking77/splits
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_FRAC, TEST_FRAC = 0.15, 0.25
# Proposed predicates (docs/13): common enough for >= 37 test positives, each with a close sibling intent.
REPORT = ["card_arrival", "pending_card_payment", "transfer_not_received_by_recipient",
          "wrong_exchange_rate_for_cash_withdrawal"]

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

parts = []
for name in ("train", "test"):
    df = pd.read_parquet(raw / f"{name}.parquet")
    parts.append(df.assign(id=[f"b77-{name}-{i}" for i in range(len(df))]))
df = pd.concat(parts, ignore_index=True).rename(columns={"label_text": "intent"})
stats = {"source": "mteb/banking77 (train + test)", "rows_raw": len(df), "text_col": "text"}

df["_norm"] = df.text.str.lower().str.split().str.join(" ")
stats["dup_groups_with_label_conflict"] = int((df.groupby("_norm").intent.nunique() > 1).sum())
df = df.drop_duplicates("_norm", keep="first").reset_index(drop=True)
stats["rows_after_dedup"] = len(df)

intents = sorted(df.intent.unique())
assert all(r in intents for r in REPORT)
for name in intents:
    df[name] = (df.intent == name).astype("int8")
stats["labels"], stats["report_labels"] = intents, REPORT

rest, test = train_test_split(df, test_size=TEST_FRAC, stratify=df.intent, random_state=SEED)
pool, val = train_test_split(rest, test_size=VAL_FRAC / (1 - TEST_FRAC), stratify=rest.intent, random_state=SEED)

cols = ["id", "text", "intent"] + intents
for name, part in [("pool", pool), ("val", val), ("test", test)]:
    part = part[cols].reset_index(drop=True)
    part.to_parquet(out / f"{name}.parquet", index=False)
    stats[name] = {"rows": len(part), "ids_sha256": hashlib.sha256("\n".join(part.id).encode()).hexdigest()[:16],
                   **{l: int(part[l].sum()) for l in intents}}

(out / "split_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps({k: v for k, v in stats.items() if k not in ("labels",)}
                 | {s: {k: stats[s][k] for k in ["rows", "ids_sha256"] + REPORT} for s in ("pool", "val", "test")},
                 indent=2))
