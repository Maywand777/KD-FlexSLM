#!/usr/bin/bash
# Per-job, node-local temp folder (deleted when the job ends). Uses
# FLEXSLM_LOCAL_CACHE if set (scripts/snellius/env.sh), else DAS-6's
# /local_scratch, else a subfolder of the job's $TMPDIR (Snellius).
if [ -n "${FLEXSLM_LOCAL_CACHE:-}" ]; then
    LOCAL_CACHE=$FLEXSLM_LOCAL_CACHE
elif [ -d /local_scratch ]; then
    LOCAL_CACHE=/local_scratch/$USER/$SLURM_JOB_ID
else
    LOCAL_CACHE=${TMPDIR:-/tmp}/flexslm_cache_$SLURM_JOB_ID
fi
mkdir -p "$LOCAL_CACHE"
trap 'rm -rf "$LOCAL_CACHE"' EXIT

# Keep a persistent HF cache if one was set (Snellius: on scratch, so teacher
# models are downloaded once, not every job); otherwise fall back to the
# per-job cache as before.
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$LOCAL_CACHE/hf_cache}
export HF_HOME=${HF_HOME:-$LOCAL_CACHE/hf_home}
cd "$SLURM_SUBMIT_DIR"
srun python3 -m scripts.run_experiment run $1 $2
