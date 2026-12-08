#!/usr/bin/bash
#SBATCH --job-name=hydrallm_reorder_hydra
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --output=./jobs/%x-%j.out

# Reorder llama-160m "the HydraLLM authors' way" (alternative to hydrallm/reorder.sh):
#   * calibration text = the authors' data/calibration/calibration.txt (Shakespeare plays,
#     ~223k characters), tokenised once without special tokens, cut into 2048-token chunks, batch 1
#   * hidden-channel magnitude measured at the input norm of every layer only
#   * heads and MLP neurons: normalised CETT (same as reorder.sh)
# Source of the text: github.com/tuhh-ncps/hydrallm (Apache-2.0), downloaded below if missing.
# Output: $FLEXSLM_SCRATCH/hydrallm_reordered/llama-160m_hydra (must match configs.py REORDERED_HYDRA_DIR),
# used by flexllama,hydrallm.kd_tinyllama_reordered_hydra.
#
#   sbatch hydrallm/reorder_hydra.sh
#   tail -n 8 jobs/hydrallm_reorder_hydra-*.out      # should end with "saved reordered checkpoint"

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

CAL_DIR="$FLEXSLM_SCRATCH/hydrallm_calib"
CAL="$CAL_DIR/calibration.txt"
if [ ! -s "$CAL" ]; then
    mkdir -p "$CAL_DIR"
    wget -q -O "$CAL" https://raw.githubusercontent.com/tuhh-ncps/hydrallm/main/data/calibration/calibration.txt
fi
echo "calibration text: $CAL ($(wc -c < "$CAL") bytes)"
head -c 300 "$CAL"; echo

python3 -m hydrallm.reorder --model JackFram/llama-160m \
    --calib-text "$CAL" --chunk-len 2048 --embed-norms input \
    --out "$FLEXSLM_SCRATCH/hydrallm_reordered/llama-160m_hydra"
