#!/usr/bin/bash
#SBATCH --job-name=hydrallm_train_1b
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=./jobs/%x-%j.out

# 1B step 3. Train one 1B-student config on 4 x H100 (94 GB; the 8B teacher + 1B student with
# AdamW do not fit on a 40 GB A100). Submit from the repo root:
#
#   sbatch hydrallm/train_1b.sh flexllama,hydrallm1b.kd_llama8b_reordered_hydra
#
# FIRST do a timing run with a short limit and read the it/s off the log:
#   sbatch --time=00:30:00 hydrallm/train_1b.sh flexllama,hydrallm1b.kd_llama8b_reordered_hydra
# then (20,000 steps / it/s) gives the run time; cost = hours x 4 GPUs x the H100 SBU rate
# (check with accinfo before and after). To continue a stopped run, submit the same command
# again (resumes from last.ckpt). Out of memory: lower nothing else, use 8 GPUs or 2 nodes.

CONFIG=${1:?"usage: sbatch hydrallm/train_1b.sh <config>   e.g. flexllama,hydrallm1b.kd_llama8b_reordered_hydra"}

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

if [ -n "${FLEXSLM_LOCAL_CACHE:-}" ]; then LOCAL_CACHE=$FLEXSLM_LOCAL_CACHE; else LOCAL_CACHE=${TMPDIR:-/tmp}/flexslm_cache_$SLURM_JOB_ID; fi
mkdir -p "$LOCAL_CACHE"
trap 'rm -rf "$LOCAL_CACHE"' EXIT
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$LOCAL_CACHE/hf_cache}
# HF_HOME comes from env.sh ($FLEXSLM_SCRATCH/hf_home): the 1B/8B weights (~19 GB) are downloaded
# once and kept. The Hugging Face login token lives there too: run `hf auth login` AFTER
# `source scripts/snellius/env.sh`, or export HF_TOKEN.
# Checkpoints of a 1B model with AdamW state are ~15 GB each in $FLEXSLM_STORAGE ($HOME by default).

echo "Training config: $CONFIG"
nvidia-smi
srun python3 -m hydrallm.run run "$CONFIG"
