#!/usr/bin/bash
#SBATCH --job-name=hydrallm_eval
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:30:00
#SBATCH --output=./jobs/%x-%j.out

# Step 4. lm-eval of a finished HydraLLM-recipe model (all 4 levels), same tasks as before:
#
#   sbatch hydrallm/eval.sh flexllama,hydrallm.kd_tinyllama
#   sbatch hydrallm/eval.sh <config> [tasks] [batch_size]
#
# Result: results/<config with , / replaced by _>.json. Calls the original
# eval/eval_lm_harness.py through hydrallm/run_eval.py (which registers the configs).
# The earlier 3-level eval took ~35 min on one A100; 4 levels should be similar (not measured).

CONFIG=${1:?"usage: sbatch hydrallm/eval.sh <config> [tasks] [batch_size]"}
TASKS=${2:-"wikitext,lambada_openai,hellaswag,piqa,arc_easy"}
BATCH=${3:-8}

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

OUT="results/$(echo "$CONFIG" | tr ',/' '__').json"
python3 -m hydrallm.run_eval --config "$CONFIG" --tasks "$TASKS" --batch_size "$BATCH" --output "$OUT"
