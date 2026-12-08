"""Run the original LTS (VIDA-NYU/LTS, commit 7dcd584) on Jigsaw, plain or with our warm start.

Runs in the LTS environment (/scratch/$USER/third_party/lts_venv: transformers 4.57, gensim, datasets),
not ours. The loop below is LTS's main_cluster.py main loop, kept line for line where it runs, with LTS's
own classes (ThompsonSampler, BertFineTuner) and settings: 10 rounds x 200 rows, BERT fine-tuned from the
previous best model each round, reward = validation weighted F1 beats the previous best (baseline 0.5),
revert otherwise, positives of failed rounds carried over (positive_data.csv), -filter_label True,
-balance True, -labeling file. Changes, all outside LTS's logic:
- labels: "-labeling file" (LTS's own mode): the sampled rows' human labels play GPT's role;
- clusters: LTS's LDATopicModel with 10 topics, fitted once on the pool (cached, shared by every run);
- seeding (numpy, random, torch) and one working directory per run (LTS keeps its state in cwd);
- --warm: round 1 labels the 200 rows nearest our example sentence instead of a Thompson-sampled cluster;
  no cluster is credited for it (LTS's update needs a chosen cluster). Rounds 2-10 are plain LTS;
- weight decay 0.0 instead of LTS's None, which crashes AdamW with LTS's pinned versions (0.0 is HF's default);
- disk: superseded checkpoints are deleted after each round;
- evaluation: after rounds 5 (1,000 labels) and 10 (2,000), the current best model scores the test split.

Writes <run_dir>/rounds.csv (one row per round: cluster, positives, val F1, improved, test F1 at 5 and 10)
<run_dir>/selected_round<k>.npy (pool ids labeled up to round k) and test_probs_round<5,10>.npy (BERT's
test probabilities), read by scripts/lts_full/evaluate.py.

Usage: python run_lts.py --data /scratch/$USER/lts_full/jigsaw --label threat --seed 0 [--warm] --out <run_dir>
"""
import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LTS = Path(os.environ.get("LTS_DIR", f"/scratch/{os.environ['USER']}/third_party/LTS"))
sys.path.insert(0, str(LTS))
from fine_tune import BertFineTuner          # noqa: E402  (LTS's code)
from thompson_sampling import ThompsonSampler  # noqa: E402

SAMPLE_SIZE, ROUNDS, N_TOPICS, BASELINE, METRIC = 200, 10, 10, 0.5, "f1"
FILTER_LABEL, BALANCE = True, True
MODEL_FINETUNE = os.environ.get("LTS_MODEL", "bert-base-uncased")   # LTS_MODEL only for CPU smoke tests
EVAL_AFTER = {5, 10}


def lda_clusters(data_dir: Path) -> pd.DataFrame:
    """LTS's preprocessing + LDA (main_cluster.py), fitted once on the pool and cached."""
    cache = data_dir / f"pool_lda{N_TOPICS}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    import nltk
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    from LDA import LDATopicModel
    from preprocessing import TextPreprocessor
    np.random.seed(0)
    data = TextPreprocessor().preprocess_df(pd.read_csv(data_dir / "pool.csv"))
    data["label_cluster"] = LDATopicModel(num_topics=N_TOPICS).fit_transform(data["clean_title"].to_list())
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    data.to_csv(tmp, index=False)
    tmp.rename(cache)
    return data


def score_test(model_dir: str, test: pd.DataFrame, label: str, save_as: str) -> dict:
    """Positive-class F1 (LTS's argmax decision) and AP of a saved model on the test split.
    Saves the test probabilities to `save_as` for evaluate.py's paired bootstrap."""
    from sklearn.metrics import average_precision_score, f1_score
    from transformers import BertForSequenceClassification, BertTokenizer
    tok = BertTokenizer.from_pretrained("bert-base-uncased")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = BertForSequenceClassification.from_pretrained(model_dir, num_labels=2).to(dev).eval()
    model = model.half() if dev == "cuda" else model
    probs = []
    with torch.no_grad():
        for i in range(0, len(test), 256):
            enc = tok(test.title.iloc[i:i + 256].tolist(), padding=True, truncation=True, max_length=512,
                      return_tensors="pt").to(dev)
            probs.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    p, y = np.concatenate(probs), test[label].to_numpy()
    np.save(save_as, p.astype(np.float32))
    return {"test_f1": f1_score(y, p >= 0.5), "test_ap": average_precision_score(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=ROUNDS)   # < 10 only for smoke tests
    args = ap.parse_args()

    data_dir = args.data.resolve()
    data = lda_clusters(data_dir)
    data["id"] = data["id"].astype(str)            # LTS joins ids as strings ('\n'.join(selected_ids))
    data["label"] = data[args.label]               # read only for sampled rows ("-labeling file")
    n_cluster = data["label_cluster"].value_counts().count()
    validation = pd.read_csv(data_dir / f"val_{args.label}.csv")
    validation["training_text"] = validation["title"]
    test = pd.read_csv(data_dir / "test.csv")
    warm_ids = np.load(data_dir / f"warm_{args.label}.npy").astype(str) if args.warm else None

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    os.chdir(args.out)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    for d in ("models", "data", "log", "results"):
        os.makedirs(d, exist_ok=True)

    baseline = BASELINE
    trainer = BertFineTuner(MODEL_FINETUNE, None, validation)
    trainer.weight_decay = 0.0   # LTS sets None, which AdamW rejects (TypeError); 0.0 is HF's default
    sampler = ThompsonSampler(n_cluster)
    log = []

    for i in range(args.rounds):
        if warm_ids is not None and i == 0:
            sample_data, chosen_bandit = data[data["id"].isin(warm_ids)], None
            sampler.selected_ids.update(sample_data["id"])
            with open("selected_ids.txt", "w") as f:
                f.write("\n".join(sampler.selected_ids))
        else:
            sample_data, chosen_bandit = sampler.get_sample_data(data, SAMPLE_SIZE, FILTER_LABEL, trainer)
        df = sample_data                                            # "-labeling file"
        n_pos_round = int(df["label"].sum())

        if os.path.exists("positive_data.csv"):
            pos = pd.read_csv("positive_data.csv")
            df = pd.concat([df, pos]).sample(frac=1)
        if BALANCE:
            if len(df[df["label"] == 1]) > 0:
                unbalanced = len(df[df["label"] == 0]) / len(df[df["label"] == 1]) > 2
                if unbalanced:
                    min_count = min(df["label"].value_counts())
                    balanced_df = pd.concat([df[df["label"] == 0].sample(min_count * 2),
                                             df[df["label"] == 1].sample(min_count)])
                    df = balanced_df.sample(frac=1).reset_index(drop=True)

        model_name = trainer.get_base_model()
        model_results = trainer.get_last_model_acc()
        if model_results:
            baseline = model_results[model_name]
        try:
            still_unbalenced = len(df[df["label"] == 0]) / len(df[df["label"] == 1]) >= 2
        except Exception:
            still_unbalenced = True

        results, _ = trainer.train_data(df, still_unbalenced)
        reward_difference = results[f"eval_{METRIC}"] - baseline
        if reward_difference > 0:
            model_name = f"models/fine_tunned_{i}_bandit_{chosen_bandit}"
            trainer.update_model(model_name, results[f"eval_{METRIC}"], save_model=True)
            if os.path.exists("positive_data.csv"):
                os.remove("positive_data.csv")
            if FILTER_LABEL:
                trainer.set_clf(True)
        else:
            trainer.update_model(model_name, baseline, save_model=False)
            if os.path.exists("positive_data.csv"):
                positive = pd.read_csv("positive_data.csv")
                df = pd.concat([df[df["label"] == 1], positive]).drop_duplicates()
            df[df["label"] == 1].to_csv("positive_data.csv", index=False)
        if chosen_bandit is not None:
            sampler.update(chosen_bandit, reward_difference)

        # ---- bookkeeping (not LTS logic) ----
        selected = np.array(sorted(int(x) for x in sampler.selected_ids))
        np.save(f"selected_round{i + 1}.npy", selected)
        row = {"round": i + 1, "labels": len(selected), "cluster": chosen_bandit, "pos_round": n_pos_round,
               "pos_total": int(data.loc[data["id"].isin(sampler.selected_ids), "label"].sum()),
               "val_f1_weighted": results[f"eval_{METRIC}"], "improved": reward_difference > 0,
               "best_model": trainer.get_base_model()}
        if i + 1 in EVAL_AFTER or i + 1 == args.rounds:
            best = trainer.get_base_model()
            if best != MODEL_FINETUNE:
                row.update(score_test(best, test, args.label, f"test_probs_round{i + 1}.npy"))
            else:                                    # never beat the 0.5 baseline: no model was kept
                np.save(f"test_probs_round{i + 1}.npy", np.zeros(len(test), np.float32))
                row.update({"test_f1": 0.0, "test_ap": float(test[args.label].mean())})
        log.append(row)
        pd.DataFrame(log).to_csv("rounds.csv", index=False)
        print(row, flush=True)
        shutil.rmtree("results", ignore_errors=True); os.makedirs("results")   # epoch checkpoints
        for m in Path("models").iterdir():                                      # superseded best models
            if str(m) != trainer.get_base_model():
                shutil.rmtree(m, ignore_errors=True)
    shutil.rmtree("models", ignore_errors=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
