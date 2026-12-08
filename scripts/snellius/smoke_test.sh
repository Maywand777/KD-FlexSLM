#!/usr/bin/bash
#SBATCH --job-name=flexslm_smoke
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --output=./jobs/%x-%j.out

# Quick check that the Snellius setup works, before spending budget on real
# runs. Submit from the repo root after scripts/snellius/setup.sh:
#
#   sbatch scripts/snellius/smoke_test.sh
#
# It checks: the environment and imports, that a GPU is visible, that the
# storage folders are writable, that the experiment registry loads, and that
# the in-place KD unit tests pass. If every step prints OK, you're ready to
# submit scripts/snellius/train.sh.
cd "$SLURM_SUBMIT_DIR"
source scripts/snellius/env.sh
export PYTHONPATH="$SLURM_SUBMIT_DIR"

FAILED=0
step() {
    local name=$1; shift
    echo "=== $name"
    if "$@"; then echo "--- OK: $name"; else echo "--- FAILED: $name"; FAILED=1; fi
}

step "GPU visible" nvidia-smi
step "imports + CUDA" python3 -c "
import torch, pytorch_lightning, transformers, datasets, timm
assert torch.cuda.is_available(), 'CUDA not available'
print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))
"
step "storage paths" python3 -c "
import config.paths as p
for name in ('SCRATCH_PATH', 'TRAINED_MODELS', 'CHECKPOINT_PATH'):
    path = getattr(p, name)
    (path / '.write_test').touch(); (path / '.write_test').unlink()
    print(f'{name:16s} {path}  (writable)')
"
step "experiment registry" python3 -m scripts.run_experiment list flexllama
step "HuggingFace download" python3 -c "
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained('JackFram/llama-160m')
print('downloaded tokenizer from the HuggingFace Hub')
"
step "unit tests (in-place KD, imports)" python3 -m unittest test.test_inplace_kd test.test_imports -v

echo
if [ "$FAILED" -eq 0 ]; then
    echo "ALL CHECKS PASSED"
else
    echo "SOME CHECKS FAILED - see the FAILED lines above"
    exit 1
fi
