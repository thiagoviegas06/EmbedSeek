#!/bin/bash
# Full LTS (VIDA-NYU/LTS) on Jigsaw, plain vs + our warm start: one run per array task, on an A100.
# 20 tasks = 2 labels (threat, identity_hate) x 2 arms (plain, warm) x 5 seeds; 10 rounds x 200 labels each.
# Needs, once (see scripts/lts_full/run_lts.py's header):
#   - LTS cloned at /scratch/$USER/third_party/LTS and its environment at /scratch/$USER/third_party/lts_venv
#   - inputs from `python -I scripts/lts_full/prepare.py` and the LDA cache pool_lda10.csv in $LTS_DATA
#   - bert-base-uncased in $HF_HOME (the job runs offline)
# Submit from the repo root, on a login node:
#   mkdir -p logs && sbatch scripts/hpc/lts_full.sbatch
# Re-run single tasks with e.g. sbatch --array=3,17 scripts/hpc/lts_full.sbatch
# Then evaluate (CPU, our environment): sbatch scripts/hpc/cpu.sbatch scripts/lts_full/evaluate.py
#SBATCH --job-name=embedseek-lts
#SBATCH --account=torch_pr_60_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
SING=${SING:-/share/apps/apptainer/bin/singularity}
IMG=${IMG:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}
OVL=${OVL:-/scratch/$USER/neuro3.ext3}
LTS_DATA=${LTS_DATA:-/scratch/$USER/lts_full/jigsaw}
RUNS=${RUNS:-/scratch/$USER/lts_full/runs}

LABELS=(threat identity_hate); ARMS=(plain warm)
i=$SLURM_ARRAY_TASK_ID
LABEL=${LABELS[$((i / 10))]}; ARM=${ARMS[$(((i / 5) % 2))]}; SEED=$((i % 5))
WARM=""; [ "$ARM" = warm ] && WARM="--warm"
OUT=$RUNS/${LABEL}_${ARM}_s${SEED}

cd "$SLURM_SUBMIT_DIR"
echo "task=$i label=$LABEL arm=$ARM seed=$SEED out=$OUT host=$(hostname) start=$(date)"
"$SING" exec --nv --overlay "$OVL:ro" "$IMG" /bin/bash -c "
  set -euo pipefail
  export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DISABLED=true
  export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false
  /scratch/$USER/third_party/lts_venv/bin/python scripts/lts_full/run_lts.py \
    --data $LTS_DATA --label $LABEL --seed $SEED $WARM --out $OUT
"
echo "done=$(date)"
