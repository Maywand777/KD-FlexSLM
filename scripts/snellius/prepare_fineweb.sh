#!/usr/bin/bash
#SBATCH --job-name=prepare_fineweb
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=02:00:00
#SBATCH --output=./jobs/%x-%j.out

# Pre-tokenize FineWeb-Edu for the memmap configs (fineweb_mm.* and
# fineweb_nc.*). Only needed for those - the plain fineweb.* configs stream the
# data and skip this step. Same arguments as data/prepare_fineweb.sh:
#
#   sbatch scripts/snellius/prepare_fineweb.sh <tokenizer> [max_tokens] [sample] [doc_separator]
#   sbatch scripts/snellius/prepare_fineweb.sh JackFram/llama-160m 3e8
#
# The exact command for each config is in a comment next to it in
# config/experiments.py. Output lands in $FLEXSLM_SCRATCH/fineweb_bin/.
#
# [Thesis, 2026-11-18] This is CPU-only work, but the budget only covers GPU
# partitions (gpu_a100, gpu_h100, gpu_mig, gpu_vis), staging and cbuild - the
# original CPU partition (genoa) is not in it. So this takes one A100 (a quarter
# node, ~128 SBU/hour) for at most 2 h: tokenizing 300M tokens should take well
# under that, the HF tokenizer uses all 18 cores. If the job hits the time limit
# the .bin files are incomplete: rerun with --time=04:00:00. Not measured yet -
# check the log's tokens/s line after the first minutes.

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

exec bash "$SLURM_SUBMIT_DIR/data/prepare_fineweb.sh" "$@"
