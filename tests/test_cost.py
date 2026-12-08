"""Cost model arithmetic (src/embedseek/cost.py)."""
import math

import pytest

from embedseek.cost import labels_to_target, llm_only_cost, query_cost

BASE = dict(embed_secs_per_row=0.0015, sample_secs=20.0, train_secs=0.01, infer_secs_per_row=2e-7)


def test_parts_add_up_to_total():
    c = query_cost(100_000, 500, 0.02, 2.5, fail_rate=0.3, cached=False, **BASE)
    parts = [v for k, v in c.items() if k != "total_usd"]
    assert c["total_usd"] == pytest.approx(sum(parts))


def test_each_term_matches_the_equation():
    n, b, p_label, p_hour = 100_000, 500, 0.02, 3600.0  # $1 per compute-second keeps the check simple
    c = query_cost(n, b, p_label, p_hour, fail_rate=0.3, cached=False, **BASE)
    assert c["embed_usd"] == pytest.approx(n * 0.0015)
    assert c["labels_usd"] == pytest.approx(b * p_label)
    assert c["sample_usd"] == pytest.approx(20.0)
    assert c["train_usd"] == pytest.approx(0.01)
    assert c["infer_usd"] == pytest.approx(n * 2e-7)
    assert c["fallback_usd"] == pytest.approx(0.3 * n * p_label)


def test_cached_drops_only_the_embedding():
    on = query_cost(100_000, 500, 0.02, 2.5, fail_rate=0.0, cached=False, **BASE)
    off = query_cost(100_000, 500, 0.02, 2.5, fail_rate=0.0, cached=True, **BASE)
    assert off["embed_usd"] == 0.0
    assert on["total_usd"] - off["total_usd"] == pytest.approx(on["embed_usd"])


def test_a_method_that_always_fails_costs_more_than_the_llm_alone():
    c = query_cost(100_000, 500, 0.02, 2.5, fail_rate=1.0, cached=True, **BASE)
    assert c["total_usd"] > llm_only_cost(100_000, 0.02)


def test_labels_to_target_interpolates_between_budgets():
    assert labels_to_target([100, 250, 500], [0.2, 0.5, 0.6], 0.35) == (175.0, "interpolated")


def test_labels_to_target_edge_cases():
    assert labels_to_target([100, 250], [0.4, 0.5], 0.3) == (100.0, "<=min")
    assert labels_to_target([100, 250, 500], [0.2, 0.4, 0.5], 0.4) == (250.0, "measured")
    labels, note = labels_to_target([100, 250], [0.1, 0.2], 0.3)
    assert math.isnan(labels) and note == ">max"


def test_labels_to_target_uses_the_first_crossing_and_any_order():
    # F1 can dip as the budget grows; the first budget that reaches the target counts.
    assert labels_to_target([500, 100, 250], [0.3, 0.1, 0.5], 0.3) == (175.0, "interpolated")
