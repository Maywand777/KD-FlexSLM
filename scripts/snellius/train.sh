#!/usr/bin/bash
#SBATCH --job-name=flexslm_train
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=./jobs/%x-%j.out

# Train one FlexSLM experiment on Snellius. Submit from the repo root:
#
#   sbatch scripts/snellius/train.sh <config>
#   sbatch scripts/snellius/train.sh flexllama,fineweb.kd_lambda05
#
# List all available configs with:
#   source scripts/snellius/env.sh && python -m scripts.run_experiment list flexllama
#
# Defaults: one full H100 node (4 GPUs, 94 GB each), matching the 4-GPU setup
# the original experiments used (keeping 4 GPUs keeps the effective batch size
# the same).
#
# Time limit: deliberately 12h (~9k SBU max on a full H100 node), not
# Snellius's 120h maximum, so a forgotten or broken run can't eat a large part
# of the budget. To continue a run, submit the same command again - training
# resumes from last.ckpt. For a longer single job, override it:
#   sbatch --time=48:00:00 scripts/snellius/train.sh <config>
#
# Flags given on the command line override the #SBATCH lines above, e.g. a
# cheaper single A100 (40 GB) for a small model or a quick test:
#
#   sbatch -p gpu_a100 --gpus-per-node=1 --ntasks-per-node=1 --cpus-per-task=18 \
#          --time=02:00:00 scripts/snellius/train.sh flexllama,fineweb.kd_lambda05
#
# Note: with fewer GPUs the effective batch size is smaller, so results won't
# match a 4-GPU run exactly. The 1.5B/1.7B configs need H100s (they OOM'd even
# on the original 48 GB GPUs without the memopt trainer).

CONFIG=${1:?"usage: sbatch scripts/snellius/train.sh <config> [hardware_config]"}
HARDWARE=${2:-}

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

echo "Training config: $CONFIG"
nvidia-smi

# Run through `bash` explicitly, so it works even when the file lost its
# execute permission (happens when files are uploaded from Windows).
exec bash "$SLURM_SUBMIT_DIR/scripts/experiment_job.sh" "$CONFIG" "$HARDWARE"
