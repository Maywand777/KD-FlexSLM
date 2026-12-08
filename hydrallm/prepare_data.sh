#!/usr/bin/bash
#SBATCH --job-name=hydrallm_data
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=02:00:00
#SBATCH --output=./jobs/%x-%j.out

# Step 1. Tokenize FineWeb-Edu for the HydraLLM-recipe configs. Submit from the repo root:
#
#   sbatch hydrallm/prepare_data.sh
#
# 983,040,000 train tokens = 20,000 steps x 49,152 tokens (HydraLLM: 20k steps x 16 x 3072),
# plus 2M validation tokens, with an EOS token after every document (HydraLLM separates
# documents with <eos>). Tokenizer: the Llama tokenizer of JackFram/llama-160m, which TinyLlama
# shares. Written to its OWN folder, so the earlier corpus (no separators) is not overwritten.
# Same program as scripts/snellius/prepare_fineweb.sh (data/prepare_fineweb.py), unchanged.
# Time: the 300M-token corpus took ~3 min, so this should take ~10-15 min (not measured).

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

OUT="$FLEXSLM_SCRATCH/fineweb_bin/hydrallm__llama-160m__eos"   # must match hydrallm/configs.py DATA_DIR
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$FLEXSLM_LOCAL_CACHE/hf_cache}

echo "Preparing HydraLLM corpus -> $OUT"
python3 -m data.prepare_fineweb --tokenizer JackFram/llama-160m --max-tokens 983040000 \
    --sample sample-10BT --doc-separator eos --out-dir "$OUT"
