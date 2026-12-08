#!/usr/bin/bash
#SBATCH --job-name=flexslm_bench_fit
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:40:00
#SBATCH --output=./jobs/%x-%j.out

# Does a ~1B student + 7B/8B teacher fit on one GPU? Prints peak memory per case.
# Submit from the repo root. Default = one A100 (40 GB); to see the H100 (94 GB):
#
#   sbatch scripts/snellius/bench_fit.sh                       # A100-40, all cases
#   sbatch -p gpu_h100 --cpus-per-task=16 scripts/snellius/bench_fit.sh   # H100-94 (16 cores per GPU there)
#   sbatch scripts/snellius/bench_fit.sh quick                 # memopt trainer only
#
# One GPU for ~15-25 min = roughly 30-60 SBU. No Hugging Face access needed (random weights).
# Not yet run on a GPU (written 2026-11-18): check the output after the first few minutes.

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

nvidia-smi --query-gpu=name,memory.total --format=csv
python -m scripts.bench_fit "$@"
