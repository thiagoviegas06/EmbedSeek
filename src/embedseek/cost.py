"""Cost model for one filter query (Direction E; definition in docs/15_cost_model.md).

C_m(N, B) = C_embed + B * p_label + C_sample + C_train + C_infer + f * N * p_label

Prices are assumptions with a low / central / high range (docs/15 §3). Compute is charged per
second at the A100 hourly price, which overstates CPU work on purpose.
"""
import numpy as np

P_LABEL = {"low": 0.002, "central": 0.02, "high": 0.20}  # $ per LLM label (LTS: ~$40 / ~2,000 GPT-4 calls)
P_GPU_HOUR = {"low": 1.19, "central": 2.50, "high": 5.07}  # $ per A100 GPU-hour, on demand


def llm_only_cost(n_rows: int, p_label: float) -> float:
    """The baseline to beat: the LLM labels every row."""
    return n_rows * p_label


def query_cost(n_rows: int, budget: int, p_label: float, p_compute_hour: float, *,
               embed_secs_per_row: float, sample_secs: float, train_secs: float,
               infer_secs_per_row: float, fail_rate: float, cached: bool) -> dict:
    """Expected $ cost of one filter query with a proxy, split into the six terms of the equation.

    `embed_secs_per_row` is summed over every encoder the method uses; `cached=True` drops it.
    `fail_rate` is the chance no usable proxy comes out, in which case the LLM labels all rows.
    """
    per_sec = p_compute_hour / 3600
    parts = {
        "embed_usd": 0.0 if cached else n_rows * embed_secs_per_row * per_sec,
        "labels_usd": budget * p_label,
        "sample_usd": sample_secs * per_sec,
        "train_usd": train_secs * per_sec,
        "infer_usd": n_rows * infer_secs_per_row * per_sec,
        "fallback_usd": fail_rate * llm_only_cost(n_rows, p_label),
    }
    parts["total_usd"] = sum(parts.values())
    return parts


def labels_to_target(budgets, f1s, target: float) -> tuple[float, str]:
    """Labels needed for mean F1 to first reach `target`, interpolating linearly between budgets.

    Returns (labels, note): note is "measured" at a budget, "interpolated" between two,
    "<=min" if the smallest budget already reaches it, and ">max" (labels = NaN) if none does.
    """
    b, f = np.asarray(budgets, dtype=float), np.asarray(f1s, dtype=float)
    order = np.argsort(b)
    b, f = b[order], f[order]
    if f[0] >= target:
        return float(b[0]), "<=min"
    for i in range(1, len(b)):
        if f[i] >= target:
            if f[i] == target:
                return float(b[i]), "measured"
            # first crossing: straight line between (b[i-1], f[i-1]) and (b[i], f[i])
            return float(b[i - 1] + (target - f[i - 1]) / (f[i] - f[i - 1]) * (b[i] - b[i - 1])), "interpolated"
    return float("nan"), ">max"
