from pathlib import Path
import os


def make_path(path: str) -> Path:
    try:
        os.makedirs(path)
    except (FileExistsError, PermissionError):
        pass
    return Path(path)


def make_file(path: str) -> Path:
    make_path(os.path.dirname(path))
    return Path(path)


ON_CLUSTER = 'SLURM_JOBID' in os.environ

HOME = os.environ.get('HOME', default='.')
TMPDIR = os.environ.get('TMPDIR', default='./tmp')
SLURM_JOBID = int(os.environ.get('SLURM_JOBID', default='0'))

PROJECT_DIR = make_path('./' if ON_CLUSTER else './.tmp')
TMPDIR = make_path(TMPDIR if ON_CLUSTER else (PROJECT_DIR / 'temp'))

# JOBDIR = make_path(f"{PROJECT_DIR}/jobs/job_{SLURM_JOBID}")
JOBDIR = make_path(f"{PROJECT_DIR}/wandb/job_{SLURM_JOBID}")

DATA_PATH = make_path(f"{PROJECT_DIR}/data")
LOG_PATH = make_path(JOBDIR / 'logs')

# Storage locations can be overridden with environment variables, so the same
# code runs on different clusters without editing this file:
#   FLEXSLM_SCRATCH  - large shared data (prepared FineWeb-Edu .bin corpora)
#   FLEXSLM_STORAGE  - parent folder for saved_models/ and checkpoints/
# scripts/snellius/env.sh sets both for Snellius. If they're unset, the
# original DAS-6 locations below are used.

# Cluster-wide shared scratch (same mount on every node, unlike node-local
# scratch) - for large derived data like the prepared FineWeb-Edu .bin files,
# which don't fit in the home quota.
_DEFAULT_SCRATCH = "/scratch/" + os.environ.get('USER', 'skalra')  # DAS-6
SCRATCH_PATH = make_path(os.environ.get('FLEXSLM_SCRATCH', _DEFAULT_SCRATCH) if ON_CLUSTER else PROJECT_DIR / 'scratch')

_STORAGE = os.environ.get('FLEXSLM_STORAGE', f"{HOME}/FlexSLM")
TRAINED_MODELS = make_path(f"{_STORAGE}/saved_models" if ON_CLUSTER else PROJECT_DIR / 'pretrained')
CHECKPOINT_PATH = make_path(f"{_STORAGE}/checkpoints" if ON_CLUSTER else PROJECT_DIR / 'checkpoints')

FIGURES = make_path(PROJECT_DIR / 'figures')

# IMAGENET_PATH = Path("/ssdstore/ImageNet")
# IMAGENET_PATH = Path("/home/dkoelma1/VisualSearch")
IMAGENET_PATH = Path("/nvmestore/skalra/imagenet")

