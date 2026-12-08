"""Paper figures. Reads finished result CSVs only; writes paper/figures/*.pdf.

fig_budget.pdf     F1 vs label budget on four tasks: Jigsaw threat and identity_hate, Banking77 (mean of
                   4 intents), Amazon at 0.1% positives. Ceiling dashed.
fig_breakeven.pdf  Share of the ceiling F1 reached vs the share of positives (Amazon levels), at 100 and
                   1,000 labels: where the warm start starts to pay off.

Usage: python -I scripts/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES, OUT = Path("results"), Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)
MODEL = "bge-base-en-v1.5"

# Fixed categorical order (reference palette slots 1-4) + a marker per method, so identity is not color-only.
STYLE = {
    "Random":                  dict(color="#257de0", marker="o"),
    "Query search":            dict(color="#f47230", marker="s"),
    "LTS-lite (cold)":         dict(color="#00b894", marker="^"),
    "Warm start + LTS-lite":   dict(color="#f2a600", marker="D"),
    "Warm start + random":     dict(color="#6a4ce2", marker="v"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.5, "lines.markersize": 4, "legend.frameon": False,
                     "pdf.fonttype": 42})


def jigsaw(label):
    d = pd.read_csv(RES / f"bandit_{MODEL}.csv").query("label == @label")
    pick = {"Random": ("random", "-"), "Query search": ("query", MODEL), "LTS-lite (cold)": ("lts_lite", MODEL),
            "Warm start + LTS-lite": ("lts_lite", MODEL + "+warm"), "Warm start + random": ("warm_random", "-")}
    curves = {m: d[(d.sampler == s) & (d.variant == v)].groupby("budget").f1.mean() for m, (s, v) in pick.items()}
    diag = pd.read_csv(RES / "encoder_diagnostics.csv")
    ceil = diag[(diag.kind == "ceiling") & (diag.metric == "f1") & (diag.model_a == MODEL) & (diag.label == label)]
    return curves, float(ceil.value.iloc[0])


NEW_PICK = {"Random": "random", "Query search": "query 1s", "LTS-lite (cold)": "LTS cold",
            "Warm start + LTS-lite": "warm 1s + LTS", "Warm start + random": "warm 1s + random"}


def new(dataset):
    s = pd.read_csv(RES / f"new_summary_{MODEL}.csv").query("dataset == @dataset")
    curves = {m: s[s.method == k].groupby("budget").f1.mean() for m, k in NEW_PICK.items()}   # mean over labels
    return curves, float(s.groupby("label").ceiling_f1.first().mean())


panels = [("Jigsaw threat (0.3%)", *jigsaw("threat")),
          ("Jigsaw identity_hate (0.9%)", *jigsaw("identity_hate")),
          ("Banking77, 4 intents (1.5%)", *new("banking77")),
          ("Amazon negative (0.1%)", *new("amazon_polarity_pct0.1"))]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9), sharex=True)
for ax, (title, curves, ceil) in zip(axes, panels):
    if np.isnan(ceil) or all(c.empty for c in curves.values()):   # results not in yet: say so, don't draw blank axes
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.text(0.5, 0.5, "results pending", transform=ax.transAxes, ha="center", va="center", color=INK2)
        ax.set_xticks([]); ax.set_yticks([])
        continue
    ax.axhline(ceil, color=INK2, lw=1, ls="--")
    ax.text(95, ceil + 0.01, "ceiling", color=INK2, ha="left", va="bottom", fontsize=6.5)
    for m, c in curves.items():
        ax.plot(c.index, c.values, label=m, **STYLE[m])
    ax.set_xscale("log")
    ax.set_xticks([100, 250, 500, 1000], ["100", "250", "500", "1k"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.0 if ceil > 0.6 else 0.6)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(title, fontsize=7.5, color=INK)
    ax.set_xlabel("labels (B)")
axes[0].set_ylabel("test F1")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.10), fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_budget.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_budget.png", dpi=200, bbox_inches="tight")

# ---- break-even share of positives ------------------------------------------------------------------
s = pd.read_csv(RES / f"new_summary_{MODEL}.csv")
s = s[s.dataset.str.startswith("amazon_polarity_pct")]
if s.empty:
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.text(0.5, 0.5, "Amazon results pending", transform=ax.transAxes, ha="center", va="center", color=INK2)
    ax.axis("off")
    fig.savefig(OUT / "fig_breakeven.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_breakeven.png", dpi=200, bbox_inches="tight")
    print("Amazon results missing: wrote placeholder figures")
    raise SystemExit
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
for ax, budget in zip(axes, [100, 1000]):
    b = s[s.budget == budget]
    for m in ["Random", "LTS-lite (cold)", "Warm start + LTS-lite", "Warm start + random"]:
        c = b[b.method == NEW_PICK[m]].sort_values("pool_share")
        ax.plot(c.pool_share * 100, c.f1 / c.ceiling_f1, label=m, **STYLE[m])
    ax.set_xscale("log")
    shares = sorted(b.pool_share.unique() * 100)
    ax.set_xticks(shares, [f"{x:g}" for x in shares], fontsize=6.5)
    ax.minorticks_off()
    for lab in ax.get_xticklabels():   # 0.5 and 1 sit close on a log axis: nudge them apart
        txt = lab.get_text()
        lab.set_horizontalalignment({"0.5": "right", "1": "left"}.get(txt, "center"))
    ax.set_ylim(0, 1.1)
    ax.axhline(0.9, color=INK2, lw=1, ls="--")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(f"B = {budget:,} labels", fontsize=7.5, color=INK)
    ax.set_xlabel("positives in table (%)")
axes[0].set_ylabel("F1 / ceiling F1")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2), fontsize=6.5)
fig.tight_layout()
fig.savefig(OUT / "fig_breakeven.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_breakeven.png", dpi=200, bbox_inches="tight")
print("wrote", *sorted(p.name for p in OUT.glob("fig_*")))
