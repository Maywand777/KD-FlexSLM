#!/usr/bin/bash
#SBATCH --job-name=hydrallm_data_1b
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=02:00:00
#SBATCH --output=./jobs/%x-%j.out

# 1B step 1. The same FineWeb-Edu corpus as hydrallm/prepare_data.sh (983,040,000 train tokens =
# 20,000 steps x 49,152, plus 2M validation tokens, EOS after every document), but tokenised with
# the Llama-3 tokenizer (128k vocab, shared by Llama-3.2-1B and Llama-3.1-8B). Tokens are stored
# as uint32 (vocab > 65535), so the files are twice as large (~4 GB). Submit from the repo root:
#
#   sbatch hydrallm/prepare_data_1b.sh
#
# Gated tokenizer: accept the Llama 3.2 licence on Hugging Face and log in first (hf auth login).

cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh

OUT="$FLEXSLM_SCRATCH/fineweb_bin/hydrallm__llama3__eos"   # must match hydrallm/configs.py DATA_DIR_1B
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$FLEXSLM_LOCAL_CACHE/hf_cache}

echo "Preparing HydraLLM 1B corpus -> $OUT"
python3 -m data.prepare_fineweb --tokenizer meta-llama/Llama-3.2-1B --max-tokens 983040000 \
    --sample sample-10BT --doc-separator eos --out-dir "$OUT"
