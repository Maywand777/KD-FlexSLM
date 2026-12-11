#!/usr/bin/bash
#SBATCH --job-name=hydrallm_reorder_hydra_1b
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --output=./jobs/%x-%j.out

# 1B step 2. Reorder Llama-3.2-1B "the HydraLLM authors' way", exactly as reorder_hydra.sh does
# for llama-160m (Shakespeare calibration text, 2048-token chunks, input-norm channel scores, CETT
# for heads and MLP neurons). Llama-3.2-1B has grouped kv heads (32 query / 8 kv): whole groups
# are reordered (see hydrallm/reorder.py). fp32 on one GPU, ~5 GB.
# Output: $FLEXSLM_SCRATCH/hydrallm_reordered/llama3.2-1b_hydra (= configs.py REORDERED_HYDRA_DIR_1B).
#
#   sbatch hydrallm/reorder_hydra_1b.sh
#   tail -n 8 jobs/hydrallm_reorder_hydra_1b-*.out      # should end with "saved reordered checkpoint"
#
# --tol: the check that the reordered model computes the same logits allows 5e-3 (fp32 rounding
# over 2048 channels and 16 layers; the 160M run used 1e-3). A real bug gives differences of ~1+.

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

CAL_DIR="$FLEXSLM_SCRATCH/hydrallm_calib"
CAL="$CAL_DIR/calibration.txt"
if [ ! -s "$CAL" ]; then
    mkdir -p "$CAL_DIR"
    wget -q -O "$CAL" https://raw.githubusercontent.com/tuhh-ncps/hydrallm/main/data/calibration/calibration.txt
fi
echo "calibration text: $CAL ($(wc -c < "$CAL") bytes)"

python3 -m hydrallm.reorder --model meta-llama/Llama-3.2-1B \
    --calib-text "$CAL" --chunk-len 2048 --embed-norms input --tol 5e-3 \
    --out "$FLEXSLM_SCRATCH/hydrallm_reordered/llama3.2-1b_hydra"
