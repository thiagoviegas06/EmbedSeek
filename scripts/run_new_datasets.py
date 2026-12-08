"""Reduced method set on the new datasets: Banking77 and the Amazon Polarity levels.

One data directory per call (a dataset, or one Amazon level), every predicate in its split_stats.json
`report_labels` unless --labels is given. Sampling and the proxy both use bge.

Methods (10 seeds unless deterministic; budgets 100, 250, 500, 1000):
- random/-            uniform random rows
- query/1s, query/5s  the whole budget by similarity to the main sentence, or to the five sentences in turn
- lts/cold            LTS-lite in bge, no warm start
- lts/1s-1enc         75 warm rows by the main sentence, then LTS-lite in bge
- lts/5s-1enc         75 warm rows by the five sentences (15 each), then LTS-lite in bge
- warm_random/1s-1enc, warm_random/5s-1enc   the same warm rows, then random rows
- with --combine (needs MiniLM and mpnet embeddings): lts/1s-3enc and lts/5s-3enc, warm rows pooled
  over the three encoders (25 or 5 per encoder-sentence pair), then LTS-lite in bge
- ceiling/-           the proxy trained on every pool label (once per predicate; budget = pool size)

Writes, with <tag> = the data dir under data/ with "/" -> "_" (e.g. amazon_polarity_pct5):
- results/new_<tag>_bge-base-en-v1.5.csv        one row per run; same columns as the Jigsaw runners, plus
  dataset, pool_share, warm_pos, pos_spread and proxy_secs (training + threshold + test scoring, for the cost model)
- results/new_<tag>_pairs_bge-base-en-v1.5.csv  paired F1/AP differences with 95% CIs (test rows x seeds)
- results/samples/new_<tag>.npz                 the sampled pool row ids of every run, key label|sampler|variant|budget|seed

Usage:
  python -I scripts/run_new_datasets.py data/banking77
  python -I scripts/run_new_datasets.py data/amazon_polarity/pct5 --combine
  python -I scripts/run_new_datasets.py <dir> --allow-todo --seeds 2 --budgets 100   # smoke test with placeholder sentences
"""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from embedseek.data import load_clusters, load_split
from embedseek.proxy import _ci, bootstrap_samples, mean_diff_ci, train_and_evaluate
from embedseek.samplers import hierarchical_lts, multi_query, random_sample
from embedseek.sentences import load_sentences

MODELS = {
    "bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
}
MAIN = "bge-base-en-v1.5"   # sampler and proxy embedding
K, WARM = 50, 75


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--labels", nargs="+", help="default: report_labels from split_stats.json")
    ap.add_argument("--budgets", nargs="+", type=int, default=[100, 250, 500, 1000])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--combine", action="store_true", help="add the three-encoder warm starts (R8)")
    ap.add_argument("--sentences", type=Path, default=Path("sentences/example_sentences.md"))
    ap.add_argument("--allow-todo", action="store_true", help="accept TODO placeholder sentences (smoke tests)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    return ap.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir
    stats = json.loads((data_dir / "splits" / "split_stats.json").read_text())
    labels = args.labels or stats["report_labels"]
    try:
        tag = str(data_dir.resolve().relative_to(Path("data").resolve())).replace("/", "_")
    except ValueError:
        tag = data_dir.name
    sentences = load_sentences(args.sentences, labels, allow_todo=args.allow_todo)
    encs = list(MODELS) if args.combine else [MAIN]
    for e in encs:
        if not (data_dir / "emb" / e / "pool.npy").exists():
            raise SystemExit(f"{data_dir}/emb/{e}/pool.npy missing: embed first (or drop --combine)")
    assert min(args.budgets) >= WARM, "every budget must cover the 75 warm rows"

    sp = {s: load_split(data_dir, s, MAIN) for s in ("pool", "val", "test")}
    emb = {e: sp["pool"].emb if e == MAIN else np.load(data_dir / "emb" / e / "pool.npy").astype(np.float32)
           for e in encs}
    assert all(len(v) == len(sp["pool"].df) for v in emb.values())
    clusters = load_clusters(data_dir, MAIN, K)
    qemb = {}   # (label, encoder) -> one normalized embedding per sentence; no bge instruction prefix
    for e in encs:
        encoder = SentenceTransformer(MODELS[e], device="cpu")
        for label in labels:
            qemb[label, e] = list(encoder.encode(sentences[label], normalize_embeddings=True).astype(np.float32))

    def warm_rows(label, source, n):
        """`n` rows by similarity to the sentences: (encoder, sentence) pairs take turns, WARM // pairs each."""
        n_sent = 1 if source.startswith("1s") else len(sentences[label])
        use = [MAIN] if source.endswith("1enc") else encs
        pairs = [(e, s) for s in range(n_sent) for e in use]
        assert WARM % len(pairs) == 0
        return multi_query([emb[e] for e, _ in pairs], [qemb[label, e][s] for e, s in pairs], n, WARM // len(pairs))

    def spread(idx, y):
        pos = idx[y[idx] == 1]
        if len(pos) < 2:
            return np.nan
        e = emb[MAIN][pos]
        return float(1 - ((e @ e.T).sum() - len(pos)) / (len(pos) * (len(pos) - 1)))

    sources = ["1s-1enc", "5s-1enc"] + (["1s-3enc", "5s-3enc"] if args.combine else [])
    rows, pairs, samples = [], [], {}
    seeds = range(args.seeds)
    for label in labels:
        y_pool, y_val, y_test = sp["pool"].y(label), sp["val"].y(label), sp["test"].y(label)
        oracle = lambda i, y=y_pool: y[i]   # samplers see a label only by asking for it

        def record(sampler, variant, budget, seed, idx, sample_secs, warm=None):
            t0 = time.perf_counter()
            res = train_and_evaluate(sp["pool"].emb[idx], y_pool[idx], sp["val"].emb, y_val, sp["test"].emb, y_test)
            proxy_secs = time.perf_counter() - t0
            f1s, aps = bootstrap_samples(y_test, res.test_scores, res.threshold)
            (f1_lo, f1_hi), (ap_lo, ap_hi) = _ci(f1s), _ci(aps)
            rows.append({"model": MAIN, "dataset": tag, "pool_share": round(float(y_pool.mean()), 5),
                         "label": label, "sampler": sampler, "variant": variant, "budget": budget, "seed": seed,
                         **res.as_dict(), "sample_secs": round(sample_secs, 3), "proxy_secs": round(proxy_secs, 3),
                         "f1_lo": f1_lo, "f1_hi": f1_hi, "ap_lo": ap_lo, "ap_hi": ap_hi,
                         "warm_pos": int(y_pool[warm].sum()) if warm is not None else np.nan,
                         "pos_spread": spread(idx, y_pool)})
            if budget < len(y_pool):
                samples[f"{label}|{sampler}|{variant}|{budget}|{seed}"] = np.asarray(idx, dtype=np.int32)
            return f1s, aps

        record("ceiling", "-", len(y_pool), -1, np.arange(len(y_pool)), 0.0)
        print(f"[{tag}/{label}] pool share {y_pool.mean():.4f}, ceiling done", flush=True)

        for budget in args.budgets:
            boot = {}

            def run(sampler, variant, seed, draw, warm=None):
                t0 = time.perf_counter()
                idx = draw()
                assert len(idx) == budget and len(np.unique(idx)) == budget
                boot.setdefault((sampler, variant), []).append(
                    record(sampler, variant, budget, seed, idx, time.perf_counter() - t0, warm))

            for seed in seeds:
                run("random", "-", seed, lambda: random_sample(len(y_pool), budget, seed))
                run("lts", "cold", seed, lambda: hierarchical_lts([emb[MAIN]], [clusters], oracle, budget, seed))
            for s in ("1s", "5s"):
                run("query", s, 0, lambda: warm_rows(label, f"{s}-1enc", budget))
            for source in sources:
                warm = warm_rows(label, source, WARM)
                rest = np.setdiff1d(np.arange(len(y_pool)), warm)
                for seed in seeds:
                    run("lts", source, seed, lambda: hierarchical_lts([emb[MAIN]], [clusters], oracle, budget, seed,
                                                                       warm_rows=warm), warm)
                    if source.endswith("1enc"):
                        run("warm_random", source, seed, lambda: np.concatenate(
                            [warm, np.random.default_rng(seed).choice(rest, budget - WARM, replace=False)]), warm)

            f1 = {k: np.array([r[0] for r in v]) for k, v in boot.items()}
            ap = {k: np.array([r[1] for r in v]) for k, v in boot.items()}
            point = pd.DataFrame(rows).query("label == @label and budget == @budget") \
                      .groupby(["sampler", "variant"])[["f1", "avg_precision"]].mean()
            for a, b in combinations(f1, 2):
                (f1_lo, f1_hi), (ap_lo, ap_hi) = mean_diff_ci(f1[a], f1[b]), mean_diff_ci(ap[a], ap[b])
                pairs.append({"model": MAIN, "dataset": tag, "label": label, "budget": budget,
                              "method_a": "/".join(a), "method_b": "/".join(b),
                              "f1_diff": point.loc[a, "f1"] - point.loc[b, "f1"], "f1_diff_lo": f1_lo, "f1_diff_hi": f1_hi,
                              "ap_diff": point.loc[a, "avg_precision"] - point.loc[b, "avg_precision"],
                              "ap_diff_lo": ap_lo, "ap_diff_hi": ap_hi})
            print(f"[{tag}/{label}] B={budget} done", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "samples").mkdir(exist_ok=True)
    out, out_pairs = args.out / f"new_{tag}_{MAIN}.csv", args.out / f"new_{tag}_pairs_{MAIN}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    pd.DataFrame(pairs).to_csv(out_pairs, index=False)
    np.savez_compressed(args.out / "samples" / f"new_{tag}.npz", **samples)

    pd.set_option("display.width", 200)
    summary = (df.groupby(["label", "budget", "sampler", "variant"], sort=False)
                 .agg(runs=("seed", "size"), trained=("trained", "mean"), n_pos=("n_pos", "mean"),
                      f1=("f1", "mean"), f1_lo=("f1_lo", "mean"), f1_hi=("f1_hi", "mean"),
                      ap=("avg_precision", "mean"), sample_secs=("sample_secs", "mean"))
                 .round(3))
    print(summary.to_string())
    print(f"wrote {out}, {out_pairs} and {args.out / 'samples' / f'new_{tag}.npz'}")


if __name__ == "__main__":
    main()
