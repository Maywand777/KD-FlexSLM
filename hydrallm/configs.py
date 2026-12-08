"""
HydraLLM-recipe experiment configs  [Thesis, added 2026-11-26].

Importing this module ADDS the configs below to the in-memory CONFIGS['flexllama'] dict
(config/experiments.py is not edited). The names start with "flexllama," so the evaluation
code, which tells LLaMA from GPT models by that prefix, works unchanged:

    python -m hydrallm.run run flexllama,hydrallm.kd_tinyllama

Setup (student 160M, teacher 1.1B)
  student  JackFram/llama-160m warm start, 12 layers, 4 levels at 25/50/75/100% of the heads:
           hidden 192/384/576/768, heads 3/6/9/12, MLP 768/1536/2304/3072
           (HydraLLM: Gemma 3 270M, k = 1..4 heads = 25/50/75/100%)
  teacher  TinyLlama-1.1B (TEACHER_PRESETS['tinyllama-1.1b']). Same 32k Llama tokenizer as the
           student, as KD needs (checked below). Frozen, bf16. (HydraLLM: a frozen full-width
           copy of the student, or Gemma 3 4B for the multimodal/fine-tuning stages.)

HydraLLM Table 9 (text) vs here
  seq length 3072, batch 16   -> 2048, 4 GPUs x 6 = 24: 49,152 tokens per step, the SAME as
                                 HydraLLM (3072 x 16). Forced change: llama-160m and TinyLlama were
                                 trained with a 2048 context, beyond that their RoPE is untrained.
  20,000 steps (~1B tokens)   -> 20,000 steps = 983,040,000 tokens, one pass over the prepared corpus
  AdamW lr 3e-4 cosine, wd 0.1, betas (0.9, 0.999), eps 1e-8, warmup 1%, grad clip 1.0   -> same
                                 (cosine goes down to 0 here, HydraLLM does not say)
  width sampling: one k per step, weights [1, 1, 1, 3]   -> same (HydraLLMKDTrainer)
  loss CE + 1e-5 z-loss + 0.1 x KD (forward KL, T = 2)     -> same (HydraLLMKDTrainer)
  bf16, seed 42, EOS between documents                     -> same (bf16-mixed, sampling seed 42,
                                 corpus prepared with --doc-separator eos)
  importance reordering before training (magnitude + CETT) -> optional: *_reordered configs, run
                                 hydrallm/reorder.sh first
  1 GPU instead of 4: pass batch_size=24 to make_hydrallm (same 20,000 steps).
"""
import os

import config.paths as paths
from config.experiments import CONFIGS, TEACHER_PRESETS, _flex_llama_dims
from networks.flexllama import FlexLLaMAConfig
from training import TrainerBuilder
from hydrallm.trainer import HydraLLMKDTrainer, HydraLLMTrainingContext

# ---- the recipe (HydraLLM Table 9, adapted as explained above) ----------------------------
SEQ_LEN = 2048
GPUS = 4
PER_GPU_BATCH = 6                                  # x 4 GPUs x 2048 tokens = 49,152 per step
TOKENS_PER_STEP = SEQ_LEN * PER_GPU_BATCH * GPUS   # = 3072 * 16 in HydraLLM
STEPS = 20_000
TRAIN_TOKENS = STEPS * TOKENS_PER_STEP             # 983,040,000
STUDENT = 'llama-160m'                             # key in TEACHER_PRESETS (used for its dims)

# Corpus folder (hydrallm/prepare_data.sh writes it) and reordered student (hydrallm/reorder.sh)
DATA_DIR = os.path.join(str(paths.SCRATCH_PATH), 'fineweb_bin', 'hydrallm__llama-160m__eos')
REORDERED_DIR = os.path.join(str(paths.SCRATCH_PATH), 'hydrallm_reordered', 'llama-160m')
# Reordered "the authors' way" (their Shakespeare calibration text, input-norm-only channel scores):
# written by hydrallm/reorder_hydra.sh
REORDERED_HYDRA_DIR = os.path.join(str(paths.SCRATCH_PATH), 'hydrallm_reordered', 'llama-160m_hydra')


def make_hydrallm(teacher: str = 'tinyllama-1.1b', n_levels: int = 4, min_frac: float = 0.25,
                  kd_weight: float = 0.1, kd_loss_type: str = 'forward',
                  student_path: str = None, level_weights=None,
                  batch_size: int = PER_GPU_BATCH, wandb_project_name: str = 'HydraLLM',
                  **context_kwargs) -> TrainerBuilder:
    """One HydraLLM-recipe experiment. student_path = local folder of a reordered student
    (default: the original JackFram/llama-160m). kd_weight = 0 trains without a teacher."""
    student = TEACHER_PRESETS[STUDENT]
    teacher_preset = TEACHER_PRESETS[teacher]
    if teacher_preset['vocab_size'] != student['vocab_size']:
        raise ValueError(
            f"teacher {teacher!r} has vocab_size={teacher_preset['vocab_size']} but the student "
            f"has {student['vocab_size']}: KD needs the same tokenizer/vocab.")
    hidden, heads, kv_heads, inter = _flex_llama_dims(
        **student['dims_spec'], n_levels=n_levels, min_frac=min_frac)
    if level_weights is None:                      # HydraLLM: [1, 1, 1, 3] = full width 3x
        level_weights = (1,) * (n_levels - 1) + ((3,) if n_levels > 1 else (1,))
    return TrainerBuilder(
        HydraLLMKDTrainer,
        FlexLLaMAConfig(
            vocab_size=student['vocab_size'], max_seq_length=SEQ_LEN,
            num_layers=student['num_layers'], hidden_dims=hidden, num_heads=heads,
            num_kv_heads=kv_heads, intermediate_dims=inter,
            rope_theta=student['rope_theta'], rms_norm_eps=student['rms_norm_eps'],
            tie_embeddings=student['tie_embeddings'], qkv_bias=student['qkv_bias'],
            pretrained_hf_model=student_path or student['hf_model'],
        ),
        HydraLLMTrainingContext(
            kd_weight=kd_weight, kd_temperature=2.0, kd_loss_type=kd_loss_type,
            z_loss_alpha=1e-5, level_weights=level_weights, sampling_seed=42,
            teacher_hf_model=teacher_preset['hf_model'], tokenizer_name=student['hf_model'],
            dataset='fineweb-edu-memmap', data_dir=DATA_DIR,
            max_seq_length=SEQ_LEN, batch_size=batch_size,
            num_levels_per_step=1,                  # only used for the W&B config record
            epochs=1, patience=100,                 # 1 pass = 20,000 steps; no early stopping
            lr_schedule='step', learning_rate=3e-4, min_learning_rate=0.0, warmup_frac=0.01,
            gradient_clip_val=1.0,
            wandb_project_name=wandb_project_name,
            **context_kwargs,
        ),
    )


HYDRALLM_CONFIGS = {
    # slimmable + forward KD from TinyLlama-1.1B: the HydraLLM recipe as published (minus reordering)
    'hydrallm.kd_tinyllama': make_hydrallm(
        wandb_project_name='HydraLLM_160m_kd_tinyllama'),
    # the same run on ONE GPU: batch 24 x 2048 = 49,152 tokens/step (same as 4 x 6), processed as
    # 4 micro-batches of 6 with summed gradients (batch 24 in one go ran out of memory even on a
    # 93 GiB H100). Separate name -> separate output/checkpoint folder, never touches the 4-GPU run.
    # Submit with --gpus-per-node=1 --ntasks-per-node=1.
    'hydrallm.kd_tinyllama_1gpu': make_hydrallm(
        batch_size=24, micro_batch_size=6, wandb_project_name='HydraLLM_160m_kd_tinyllama_1gpu'),
    # + importance reordering of the student before training (run hydrallm/reorder.sh first)
    'hydrallm.kd_tinyllama_reordered': make_hydrallm(
        student_path=REORDERED_DIR, wandb_project_name='HydraLLM_160m_kd_tinyllama_reordered'),
    # same, but reordered the way the HydraLLM authors' code does it (run hydrallm/reorder_hydra.sh first)
    'hydrallm.kd_tinyllama_reordered_hydra': make_hydrallm(
        student_path=REORDERED_HYDRA_DIR,
        wandb_project_name='HydraLLM_160m_kd_tinyllama_reordered_hydra'),
    # thesis variant: reverse KL instead of forward KL
    'hydrallm.kd_tinyllama_reverse': make_hydrallm(
        kd_loss_type='reverse', wandb_project_name='HydraLLM_160m_kd_tinyllama_reverse'),
    'hydrallm.kd_tinyllama_reverse_reordered': make_hydrallm(
        kd_loss_type='reverse', student_path=REORDERED_DIR,
        wandb_project_name='HydraLLM_160m_kd_tinyllama_reverse_reordered'),
    # slimmable WITHOUT teacher, same recipe (proposal config 2)
    'hydrallm.nokd': make_hydrallm(
        kd_weight=0.0, wandb_project_name='HydraLLM_160m_nokd'),
    # slimmable, NO teacher, student reordered the authors' way (partner of ..._reordered_hydra:
    # isolates what the teacher adds once the small widths are reordered; run hydrallm/reorder_hydra.sh first)
    'hydrallm.nokd_reordered_hydra': make_hydrallm(
        kd_weight=0.0, student_path=REORDERED_HYDRA_DIR,
        wandb_project_name='HydraLLM_160m_nokd_reordered_hydra'),
    # SAME-SIZE teacher (a frozen copy of the original llama-160m = the paper's text-only recipe), student reordered
    # the authors' way: compare with ..._reordered_hydra (1.1B teacher) and nokd_reordered_hydra (no teacher)
    'hydrallm.kd_samesize_reordered_hydra': make_hydrallm(
        teacher='llama-160m', student_path=REORDERED_HYDRA_DIR,
        wandb_project_name='HydraLLM_160m_kd_samesize_reordered_hydra'),
    # fixed full-width model, no teacher, same data/steps/LR (proposal config 1)
    'hydrallm.fixed': make_hydrallm(
        n_levels=1, kd_weight=0.0, wandb_project_name='HydraLLM_160m_fixed'),
}

for _name, _builder in HYDRALLM_CONFIGS.items():
    CONFIGS['flexllama'][_name] = _builder
