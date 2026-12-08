#!/usr/bin/bash
#SBATCH --job-name=flexslm_eval
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=12:00:00
#SBATCH --output=./jobs/%x-%j.out

# Evaluate a finished model on Snellius (same arguments as eval/eval_job.sh,
# which this calls - see that file for details). Submit from the repo root:
#
#   sbatch scripts/snellius/eval.sh wiki <config>              # quick per-level perplexity
#   sbatch scripts/snellius/eval.sh lm   <config> [tasks] [bs] # full lm-eval-harness suite
#
# One A100 is plenty for evaluation. For the 1.5B/1.7B models, if you hit
# out-of-memory, add -p gpu_h100 --cpus-per-task=16 or lower the batch size.

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

exec bash "$SLURM_SUBMIT_DIR/eval/eval_job.sh" "$@"
