#!/usr/bin/bash
#SBATCH --job-name=hydrallm_train
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=18
#SBATCH --time=12:00:00
#SBATCH --output=./jobs/%x-%j.out

# Step 3. Train one HydraLLM-recipe experiment on 4 x A100. Submit from the repo root:
#
#   sbatch hydrallm/train.sh flexllama,hydrallm.kd_tinyllama
#
# Configs: flexllama,hydrallm.{kd_tinyllama, kd_tinyllama_reordered, kd_tinyllama_reverse,
#          kd_tinyllama_reverse_reordered, nokd, fixed}   (see hydrallm/configs.py)
# 20,000 steps; a rough estimate is 25-30 A100-hours (~3-4k SBU) per run, NOT measured:
# look at the it/s in the log after a few minutes and compare with `accinfo`.
# Time limit 12 h = ~6k SBU max, so a broken run cannot eat the budget. To continue an
# unfinished run, submit the same command again (resumes from last.ckpt).
# One GPU instead of 4 needs per-GPU batch 24: make_hydrallm(batch_size=24) in configs.py.
# Same as scripts/snellius/train.sh + scripts/experiment_job.sh, but starts hydrallm.run.
#
# Look at the log 5 minutes after the start; scancel if it is still on "Sanity Checking"
# (an intermittent 4-GPU hang happened before, see THESIS_LOG.md).

CONFIG=${1:?"usage: sbatch hydrallm/train.sh <config>   e.g. flexllama,hydrallm.kd_tinyllama"}

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

if [ -n "${FLEXSLM_LOCAL_CACHE:-}" ]; then LOCAL_CACHE=$FLEXSLM_LOCAL_CACHE; else LOCAL_CACHE=${TMPDIR:-/tmp}/flexslm_cache_$SLURM_JOB_ID; fi
mkdir -p "$LOCAL_CACHE"
trap 'rm -rf "$LOCAL_CACHE"' EXIT
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$LOCAL_CACHE/hf_cache}
export HF_HOME=${HF_HOME:-$LOCAL_CACHE/hf_home}

echo "Training config: $CONFIG"
nvidia-smi
srun python3 -m hydrallm.run run "$CONFIG"
