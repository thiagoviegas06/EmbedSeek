"""Robustness check: do the new-dataset findings hold with a second, independently written set of example sentences?

Main set: sentences/example_sentences.md (Prashanth) -> results/. Second set: sentences/example_sentences_claude.md
-> results/sentences_claude/. Run summarize_new_datasets.py on both first.

For every key paired comparison (results/new_key_pairs_*.csv) and cell (dataset x label x budget), reports
whether the two sets agree on the outcome: A significantly better, B significantly better, or no significant
difference. Writes results/sentence_set_agreement_bge-base-en-v1.5.csv and prints a table per question.

Usage: python -I scripts/compare_sentence_sets.py
"""
from pathlib import Path

import pandas as pd

MODEL = "bge-base-en-v1.5"
KEYS = ["dataset", "label", "budget", "question"]


def outcome(df):
    return df.assign(outcome=["A" if lo > 0 else "B" if hi < 0 else "tie" for lo, hi in zip(df.f1_diff_lo, df.f1_diff_hi)])


main = outcome(pd.read_csv(Path("results") / f"new_key_pairs_{MODEL}.csv"))
alt = outcome(pd.read_csv(Path("results/sentences_claude") / f"new_key_pairs_{MODEL}.csv"))
m = main.merge(alt, on=KEYS, suffixes=("_main", "_alt"))
m["agree"] = m.outcome_main == m.outcome_alt
m["opposite"] = ((m.outcome_main == "A") & (m.outcome_alt == "B")) | ((m.outcome_main == "B") & (m.outcome_alt == "A"))
m.to_csv(Path("results") / f"sentence_set_agreement_{MODEL}.csv", index=False)

summary = m.groupby("question", sort=False).agg(cells=("agree", "size"), agree=("agree", "sum"),
                                                opposite=("opposite", "sum"),
                                                main_A=("outcome_main", lambda s: (s == "A").sum()),
                                                alt_A=("outcome_alt", lambda s: (s == "A").sum()),
                                                main_B=("outcome_main", lambda s: (s == "B").sum()),
                                                alt_B=("outcome_alt", lambda s: (s == "B").sum()))
summary["mean_abs_diff"] = m.assign(d=(m.f1_diff_main - m.f1_diff_alt).abs()).groupby("question", sort=False).d.mean().round(3)
print("A = first method significantly better, B = second significantly better (95% CI)\n")
print(summary.to_string())
print(f"\noverall: {m.agree.sum()} of {len(m)} cells agree; {m.opposite.sum()} significant in opposite directions")
