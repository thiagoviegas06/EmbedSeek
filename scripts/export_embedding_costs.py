"""Collect embedding times from every data/**/emb/<model>/meta.json into results/embedding_costs.csv.

The embeddings themselves are gitignored; this small CSV is tracked so the cost model can be built
without cluster access. Re-run after embedding a new dataset:
    python -I scripts/export_embedding_costs.py
"""
import csv
import json
from pathlib import Path

OUT = Path("results/embedding_costs.csv")


def main() -> None:
    rows = []
    for meta in sorted(Path("data").glob("**/emb/*/meta.json")):
        d = json.loads(meta.read_text())
        dataset = str(meta.parent.parent.parent.relative_to("data"))
        for split, s in d["splits"].items():
            rows.append({
                "dataset": dataset, "model": d["model"], "device": d["device"],
                "batch_size": d["batch_size"], "dim": d["dim"], "split": split,
                "rows": s["rows"], "seconds": s["seconds"],
                "ms_per_1k_rows": round(1e6 * s["seconds"] / s["rows"], 1),
                "derived": "derived_from" in d,
            })
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}: {len(rows)} rows")


if __name__ == "__main__":
    main()
