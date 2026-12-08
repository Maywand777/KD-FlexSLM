#!/usr/bin/bash
#SBATCH --job-name=hydrallm_reorder
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --output=./jobs/%x-%j.out

# Step 2 (optional, only for the *_reordered configs). Reorder llama-160m by importance
# (HydraLLM: magnitude for embeddings, CETT for heads and MLP). Run AFTER prepare_data.sh:
#
#   sbatch hydrallm/reorder.sh
#
# Scores 128 windows x 1024 tokens of the validation split, permutes the weights, checks that
# the logits did not change, and saves a normal Hugging Face folder to
# $FLEXSLM_SCRATCH/hydrallm_reordered/llama-160m (must match hydrallm/configs.py REORDERED_DIR).
# Takes about a minute on one A100 (not measured).

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

python3 -m hydrallm.reorder --model JackFram/llama-160m \
    --calib-bin "$FLEXSLM_SCRATCH/fineweb_bin/hydrallm__llama-160m__eos/val.bin" \
    --out "$FLEXSLM_SCRATCH/hydrallm_reordered/llama-160m"
