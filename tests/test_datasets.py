"""Banking77 and Amazon Polarity: frozen splits disjoint, leak-free, on target and aligned. Skipped if not built.

Covers every data/**/splits/split_stats.json with a `labels` key (Jigsaw predates it: test_data_integrity.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1] / "data"
SPLITS = ("pool", "val", "test")


def _stats(d: Path) -> dict:
    return json.loads((d / "splits" / "split_stats.json").read_text())


DATASETS = sorted({p.parents[1] for p in ROOT.glob("*/splits/split_stats.json")}
                  | {p.parents[1] for p in ROOT.glob("*/*/splits/split_stats.json")})
DATASETS = [d for d in DATASETS if "labels" in _stats(d)]
LEVELS = [d for d in DATASETS if _stats(d).get("src_level")]
EMBEDDED = [(d, m.name) for d in DATASETS for m in sorted((d / "emb").glob("*")) if (m / "meta.json").exists()]
ids = lambda pairs: [f"{d.relative_to(ROOT)}" if isinstance(d, Path) else f"{d[0].relative_to(ROOT)}:{d[1]}" for d in pairs]

needs = lambda xs: pytest.mark.skipif(not xs, reason="not built")


def load(d: Path) -> dict:
    return {s: pd.read_parquet(d / "splits" / f"{s}.parquet") for s in SPLITS}


def norm(s: pd.Series) -> set:
    return set(s.str.lower().str.split().str.join(" "))


@needs(DATASETS)
@pytest.mark.parametrize("d", DATASETS, ids=ids(DATASETS))
def test_ids_disjoint_and_counts_match_stats(d):
    sp, st = load(d), _stats(d)
    a, b, c = (set(sp[s].id) for s in SPLITS)
    assert not (a & b) and not (a & c) and not (b & c)
    for s in SPLITS:
        assert len(sp[s]) == st[s]["rows"]
        assert sp[s][st["labels"]].isin([0, 1]).all().all()
        for l in st["report_labels"]:
            assert int(sp[s][l].sum()) == st[s][l]


@needs(DATASETS)
@pytest.mark.parametrize("d", [d for d in DATASETS if d not in LEVELS], ids=ids([d for d in DATASETS if d not in LEVELS]))
def test_no_text_shared_across_splits(d):   # levels are row subsets of pct50, so checking pct50 covers them
    sp, col = load(d), _stats(d)["text_col"]
    t = {s: norm(sp[s][col]) for s in SPLITS}
    assert not (t["pool"] & t["test"]) and not (t["val"] & t["test"]) and not (t["pool"] & t["val"])


@needs(DATASETS)
@pytest.mark.parametrize("d", DATASETS, ids=ids(DATASETS))
def test_val_and_test_prevalence_match_pool(d):
    sp, st = load(d), _stats(d)
    for l in st["report_labels"]:
        for s in ("val", "test"):
            assert sp[s][l].mean() == pytest.approx(sp["pool"][l].mean(), rel=0.15)


@needs(LEVELS)
@pytest.mark.parametrize("d", LEVELS, ids=ids(LEVELS))
def test_level_is_nested_subset_of_pct50_on_target(d):
    st, full = _stats(d), load(d.parent / "pct50")
    sp = load(d)
    for s in SPLITS:
        f, part = full[s], sp[s]
        rows = part.src_row.to_numpy()
        assert len(np.unique(rows)) == len(rows) and (np.diff(rows) > 0).all()
        assert (f.id.to_numpy()[rows] == part.id.to_numpy()).all()       # src_row points at the same review
        assert set(f.id[f.negative == 0]) == set(part.id[part.negative == 0])   # every non-matching row kept
        assert part.negative.mean() == pytest.approx(st["target_share"], rel=0.02)
    # nested: positives kept at a lower share are kept at every higher share
    higher = [x for x in LEVELS if _stats(x)["target_share"] > st["target_share"]]
    for h in higher:
        hp = load(h)
        for s in SPLITS:
            assert set(sp[s].id[sp[s].negative == 1]) <= set(hp[s].id[hp[s].negative == 1])


@needs(EMBEDDED)
@pytest.mark.parametrize("d,model", EMBEDDED, ids=ids(EMBEDDED))
def test_embeddings_aligned_and_normalized(d, model):
    sp = load(d)
    for s in SPLITS:
        emb = np.load(d / "emb" / model / f"{s}.npy", mmap_mode="r")
        assert len(emb) == len(sp[s])
        sample = np.asarray(emb[:: max(1, len(emb) // 2000)]).astype(np.float32)
        assert np.allclose(np.linalg.norm(sample, axis=1), 1.0, atol=1e-2)
        if _stats(d).get("src_level"):   # a derived level's rows are exact slices of pct50's
            src = np.load(d.parent / "pct50" / "emb" / model / f"{s}.npy", mmap_mode="r")
            rows = sp[s].src_row.to_numpy()[:: max(1, len(sp[s]) // 500)]
            idx = np.searchsorted(sp[s].src_row.to_numpy(), rows)
            assert np.array_equal(np.asarray(src[rows]), np.asarray(emb[idx]))


@needs([e for e in EMBEDDED if e[1] == "all-MiniLM-L6-v2" and not _stats(e[0]).get("src_level")])
@pytest.mark.parametrize("d", [e[0] for e in EMBEDDED if e[1] == "all-MiniLM-L6-v2" and not _stats(e[0]).get("src_level")])
def test_cached_embeddings_match_fresh_encoding(d):
    """Row i of the cache must be the embedding of row i's text (catches any misalignment)."""
    from sentence_transformers import SentenceTransformer

    pool, col = load(d)["pool"], _stats(d)["text_col"]
    rows = np.random.default_rng(0).choice(len(pool), 20, replace=False)
    fresh = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu").encode(
        pool[col].iloc[rows].tolist(), normalize_embeddings=True)
    cached = np.load(d / "emb" / "all-MiniLM-L6-v2" / "pool.npy")[rows].astype(np.float32)
    assert (np.sum(fresh * cached, axis=1) > 0.99).all()
