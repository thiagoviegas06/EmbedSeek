"""Paper figures for Jigsaw: test F1 vs budget, and choose vs combine.

Reads only committed result CSVs (bge proxy), so it runs anywhere without data/.

Usage: python -I scripts/plot_paper_figures.py
Writes results/figures/paper_f1_vs_budget.png and results/figures/paper_choose_vs_combine.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROXY = "bge-base-en-v1.5"
RESULTS = Path("results")
OUT = RESULTS / "figures"
BUDGETS = [100, 250, 500, 1000]
CEILING = {"threat": 0.48, "identity_hate": 0.52}   # encoder_diagnostics.csv: bge proxy on all 143K pool labels
TITLES = {"threat": "threat (0.30% of pool)", "identity_hate": "identity_hate (0.88% of pool)"}

# Reference palette (light mode), shared with make_figures.py.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
METHODS = [  # (sampler, variant, label, color, marker, linestyle)
    ("random", "-", "Random", "#2a78d6", "o", "-"),
    ("query", PROXY, "Query search (bge)", "#eb6834", "s", "-"),
    ("lts_lite", PROXY, "LTS-lite (bge), cold", "#8a8985", "v", "--"),
    ("warm_random", "-", "Warm start + random rows", "#9b5fd0", "P", "-"),
    ("lts_lite", f"{PROXY}+warm", "Warm start + LTS-lite (bge)", "#1baf7a", "^", "-"),
    ("hier_lts", "share+warm", "Two-level bandit + warm start", "#eda100", "D", "-"),
]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
                     "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# --- Figure 2: test F1 vs budget ---------------------------------------------------------------
runs = pd.read_csv(RESULTS / f"bandit_{PROXY}.csv").fillna({"variant": "-"})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), facecolor=SURFACE, sharey=True)
for ax, label in zip(axes, CEILING):
    style(ax)
    sub = runs[runs.label == label]
    for sampler, variant, name, color, marker, ls in METHODS:
        s = sub[(sub.sampler == sampler) & (sub.variant == variant)]
        g = s.groupby("budget").f1.agg(["mean", "std"]).reindex(BUDGETS)
        ax.plot(BUDGETS, g["mean"], color=color, lw=2, ls=ls, marker=marker, ms=6.5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=name, zorder=3)
        if s.seed.nunique() > 1:
            ax.fill_between(BUDGETS, (g["mean"] - g["std"]).clip(lower=0), g["mean"] + g["std"],
                            color=color, alpha=0.10, lw=0, zorder=2)
    ax.axhline(CEILING[label], color=INK_2, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate(f"ceiling, all 143K pool labels: {CEILING[label]:.2f}", xy=(BUDGETS[0], CEILING[label]),
                xytext=(0, 4), textcoords="offset points", fontsize=8.5, color=INK_2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
    ax.minorticks_off()
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Labels (budget B)")
    ax.set_title(TITLES[label], loc="left", fontsize=11, fontweight="bold", color=INK)
axes[0].set_ylabel("Test F1 (mean of 10 seeds, ±1 sd)")
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(rect=(0, 0, 1, 0.93))
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "paper_f1_vs_budget.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
print(f"wrote {OUT / 'paper_f1_vs_budget.png'}")

# --- Figure 3: choose vs combine (paired F1 differences, 95% CI) --------------------------------
bandit_pairs = pd.read_csv(RESULTS / f"bandit_pairs_{PROXY}.csv")
warm_pairs = pd.read_csv(RESULTS / f"warm_start_pairs_{PROXY}.csv")
ROWS = [  # (group, label, pairs csv, method a, method b, predicate)
    ("Choose", "Bandit − LTS-lite on bge, threat", bandit_pairs,
     "hier_lts/share+warm", f"lts_lite/{PROXY}+warm", "threat"),
    ("Choose", "Bandit − LTS-lite on bge, identity_hate", bandit_pairs,
     "hier_lts/share+warm", f"lts_lite/{PROXY}+warm", "identity_hate"),
    ("Choose", "Bandit − LTS-lite on MiniLM, identity_hate", bandit_pairs,
     "hier_lts/share+warm", "lts_lite/all-MiniLM-L6-v2+warm", "identity_hate"),
    ("Combine", "3 encoders − 1, five sentences, identity_hate", warm_pairs,
     "lts_minilm/5s-3enc", "lts_minilm/5s-1enc", "identity_hate"),
    ("Combine", "3 encoders − 1, one sentence, threat", warm_pairs,
     "lts_minilm/1s-3enc", "lts_minilm/1s-1enc", "threat"),
]


def diff(pairs, a, b, label, budget):
    s = pairs[(pairs.label == label) & (pairs.budget == budget)]
    r = s[(s.method_a == a) & (s.method_b == b)]
    if len(r):
        r = r.iloc[0]
        return r.f1_diff, r.f1_diff_lo, r.f1_diff_hi
    r = s[(s.method_a == b) & (s.method_b == a)].iloc[0]   # stored the other way round
    return -r.f1_diff, -r.f1_diff_hi, -r.f1_diff_lo


BUDGET_COLORS = {100: "#2a78d6", 250: "#1baf7a", 500: "#eda100", 1000: "#eb6834"}
fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
style(ax)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.grid(axis="y", visible=False)
for i, (group, name, pairs, a, b, label) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    for k, budget in enumerate(BUDGETS):
        d, lo, hi = diff(pairs, a, b, label, budget)
        yy = y + 0.27 - k * 0.18
        sig = lo > 0 or hi < 0
        ax.plot([lo, hi], [yy, yy], color=BUDGET_COLORS[budget], lw=1.8, zorder=2)
        ax.plot(d, yy, marker="o", ms=6, color=BUDGET_COLORS[budget] if sig else SURFACE,
                markeredgecolor=BUDGET_COLORS[budget], markeredgewidth=1.5, zorder=3,
                label=f"B = {budget}" if i == 0 else None)
ax.axvline(0, color=INK_2, lw=1)
ax.set_yticks(range(len(ROWS)), [f"{g}: {n}" for g, n, *_ in ROWS][::-1])
ax.set_ylim(-0.6, len(ROWS) - 0.4)
ax.axhline(1.5, color=GRID, lw=1)
ax.set_xlabel("Paired difference in test F1, 95% CI (filled = CI excludes 0)")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
ax.set_title("Choosing an encoder online ties; pooling encoders in the warm start helps",
             loc="left", fontsize=11, fontweight="bold", color=INK)
fig.tight_layout()
fig.savefig(OUT / "paper_choose_vs_combine.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
print(f"wrote {OUT / 'paper_choose_vs_combine.png'}")
