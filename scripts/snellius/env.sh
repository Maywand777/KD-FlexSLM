# Snellius environment for FlexSLM.
#
# Every Snellius job script in this folder sources this file, so this is the
# ONE place to change paths or the Python version. Use it in your own login
# shell too, e.g. before running `python -m scripts.run_experiment list ...`:
#
#   source scripts/snellius/env.sh
#
# (It's meant to be sourced, not executed.)

# --- Software -----------------------------------------------------------------
# Python comes from Snellius's module system; the packages live in a virtualenv
# created by scripts/snellius/setup.sh. If the module name below doesn't exist
# any more, run `module load 2024 && module avail Python` and update it here
# (then re-run setup.sh, since a venv is tied to the Python it was made with).
FLEXSLM_MODULE_STACK=${FLEXSLM_MODULE_STACK:-2024}
FLEXSLM_PY_MODULE=${FLEXSLM_PY_MODULE:-Python/3.12.3-GCCcore-13.3.0}
export FLEXSLM_VENV=${FLEXSLM_VENV:-$HOME/venvs/flexslm}

module purge
module load "$FLEXSLM_MODULE_STACK"
module load "$FLEXSLM_PY_MODULE"
if [ -f "$FLEXSLM_VENV/bin/activate" ]; then
    source "$FLEXSLM_VENV/bin/activate"
else
    echo "WARNING: no virtualenv at $FLEXSLM_VENV - run scripts/snellius/setup.sh first" >&2
fi

# --- Storage (read by config/paths.py) ----------------------------------------
# Large shared data: prepared FineWeb-Edu corpora (can be tens of GB each) and
# the HuggingFace model cache. /scratch-shared is visible from every node but
# is periodically cleaned of old files (see SURF's Snellius docs for the
# current policy) - if you get a project space (/projects/0/<name>), point
# this there instead.
export FLEXSLM_SCRATCH=${FLEXSLM_SCRATCH:-/scratch-shared/$USER/flexslm}

# Trained models (saved_models/) and resumable training checkpoints
# (checkpoints/). Checkpoints of 1B+ models are ~20 GB each, so $HOME's quota
# fills quickly - move this to a project space too once you have one.
export FLEXSLM_STORAGE=${FLEXSLM_STORAGE:-$HOME/FlexSLM}

# HuggingFace cache for models/tokenizers: persistent, so teachers are
# downloaded once instead of in every job. (Dataset caches stay per-job, as
# in the original setup - see scripts/experiment_job.sh.)
export HF_HOME=${HF_HOME:-$FLEXSLM_SCRATCH/hf_home}

# Per-job temp folder on the node's local disk. Snellius gives every job its
# own $TMPDIR (cleaned up afterwards); we use a subfolder of it. Only set
# inside a job: if this file is sourced on a login node, the job works it out
# itself (see scripts/experiment_job.sh) rather than inheriting a login-node path.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    export FLEXSLM_LOCAL_CACHE=${TMPDIR:-/tmp/$USER}/flexslm_cache_$SLURM_JOB_ID
fi

# Reduces GPU memory fragmentation (the original memopt runs needed this).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$FLEXSLM_SCRATCH" "$FLEXSLM_STORAGE" "$HF_HOME"
