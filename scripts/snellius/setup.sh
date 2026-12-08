#!/usr/bin/bash
# One-time setup on Snellius. Run this on a LOGIN node, from the repo root:
#
#   bash scripts/snellius/setup.sh
#
# It creates the Python virtualenv, installs the requirements, and creates the
# folders the job scripts expect. Safe to re-run.
cd "$(dirname "$0")/../.." || exit 1   # repo root
REPO_ROOT=$(pwd)

# Sourced before `set -u`: the module system and venv scripts aren't written
# for strict mode.
source scripts/snellius/env.sh
set -eo pipefail

if [ ! -f "$FLEXSLM_VENV/bin/activate" ]; then
    echo ">> Creating virtualenv at $FLEXSLM_VENV"
    python3 -m venv "$FLEXSLM_VENV"
    source "$FLEXSLM_VENV/bin/activate"
fi

echo ">> Installing requirements (this takes a few minutes)"
pip install --upgrade pip
pip install -r requirements.txt

# Job scripts write their logs to ./jobs/ - SLURM does not create that folder
# itself, and a job whose log folder is missing fails without any output.
mkdir -p "$REPO_ROOT/jobs" "$REPO_ROOT/results"

echo ">> Checking the install"
python3 -c "import torch, pytorch_lightning, transformers, datasets, timm; print('torch', torch.__version__, '| lightning', pytorch_lightning.__version__, '| transformers', transformers.__version__)"

cat <<EOF

Setup done.
  virtualenv:        $FLEXSLM_VENV
  shared data/cache: $FLEXSLM_SCRATCH
  models/checkpoints: $FLEXSLM_STORAGE

Still to do by hand (once):
  1. source scripts/snellius/env.sh
  2. wandb login                 # paste your W&B API key
  3. huggingface-cli login       # only needed for gated models (Llama-2/3)
Then run the smoke test:
  sbatch scripts/snellius/smoke_test.sh
EOF
