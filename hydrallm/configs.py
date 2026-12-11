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

1B student + 8B teacher  [added 2026-12-10, after the supervisor's go]
  student  meta-llama/Llama-3.2-1B warm start (16 layers, hidden 2048, 32 query heads, 8 kv heads,
           MLP 8192, tied embeddings, 128k vocab). 4 levels at 25/50/75/100% of the kv GROUPS
           (one kv head + its 4 query heads): heads 8/16/24/32, kv heads 2/4/6/8, hidden
           512/1024/1536/2048, MLP 2048/4096/6144/8192 (_gqa_dims). Whole groups only, so every
           query head keeps the kv head it was pretrained with (the generic _flex_llama_dims would
           give the small levels 8 kv heads for 8 query heads and break that pairing).
  teacher  meta-llama/Llama-3.1-8B (same 128k Llama-3 tokenizer). Frozen, bf16.
  recipe   identical to the 160M runs (same steps, tokens/step, LR, loss, sampling, reordering the
           authors' way), on a corpus tokenised with the Llama-3 tokenizer (prepare_data_1b.sh).
           Per GPU 6 sequences, run as 6 micro-batches of 1: a 128k vocab makes every logit
           tensor ~1 GB per sequence. Needs H100s (94 GB): student + AdamW ~20 GB, teacher ~16 GB.
  Both models are gated on Hugging Face: accept the licence on the model pages and log in
  (hf auth login, or export HF_TOKEN) on Snellius before the first job.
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


# ---- 1B student + 8B teacher (added 2026-12-10) --------------------------------------------
STUDENT_1B = 'llama3.2-1b'
TEACHER_8B = 'llama3.1-8b'
DATA_DIR_1B = os.path.join(str(paths.SCRATCH_PATH), 'fineweb_bin', 'hydrallm__llama3__eos')
REORDERED_HYDRA_DIR_1B = os.path.join(str(paths.SCRATCH_PATH), 'hydrallm_reordered', 'llama3.2-1b_hydra')
MICRO_BATCH_1B = 1


def _gqa_dims(hidden, heads, kv_heads, intermediate, n_levels=4, min_frac=0.25):
    """Level sizes that cut WHOLE kv groups (kv head + its heads/kv_heads query heads).

    Level fractions are evenly spaced from min_frac to 1 (as _flex_llama_dims); level i keeps
    round(kv_heads * frac) groups, i.e. that many kv heads and g times as many query heads, the
    hidden size is heads * head_dim and the MLP width is intermediate * frac (multiple of 64).
    For an MHA model (kv_heads == heads) this gives the same sizes as _flex_llama_dims."""
    if heads % kv_heads:
        raise ValueError(f"{heads} heads cannot be split into {kv_heads} kv groups")
    g, head_dim = heads // kv_heads, hidden // heads
    fracs = [1.0] if n_levels == 1 else [
        min_frac + (1.0 - min_frac) * i / (n_levels - 1) for i in range(n_levels)]
    hs, hd, kvs, im = [], [], [], []
    for i, frac in enumerate(fracs):
        last = i == len(fracs) - 1
        kv = kv_heads if last else min(kv_heads, max(1, round(kv_heads * frac)))
        if kvs and kv <= kvs[-1]:
            raise ValueError(f"{n_levels} levels from {min_frac} do not fit in {kv_heads} kv groups")
        m = intermediate if last else min(intermediate, max(64, round(intermediate * frac / 64) * 64))
        kvs.append(kv); hs.append(kv * g); hd.append(kv * g * head_dim); im.append(m)
    return tuple(hd), tuple(hs), tuple(kvs), tuple(im)


def make_hydrallm(teacher: str = 'tinyllama-1.1b', n_levels: int = 4, min_frac: float = 0.25,
                  kd_weight: float = 0.1, kd_loss_type: str = 'forward',
                  student_path: str = None, level_weights=None,
                  batch_size: int = PER_GPU_BATCH, wandb_project_name: str = 'HydraLLM',
                  student: str = STUDENT, data_dir: str = DATA_DIR,
                  level_selection: str = 'weighted', levels_per_step: int = 1,
                  **context_kwargs) -> TrainerBuilder:
    """One HydraLLM-recipe experiment. student = TEACHER_PRESETS key of the warm-start model
    (default llama-160m); student_path = local folder of a reordered copy of it.
    kd_weight = 0 trains without a teacher. data_dir = corpus tokenised with the student's tokenizer."""
    student_key = student
    student = TEACHER_PRESETS[student_key]
    teacher_preset = TEACHER_PRESETS[teacher]
    if teacher_preset['vocab_size'] != student['vocab_size']:
        raise ValueError(
            f"teacher {teacher!r} has vocab_size={teacher_preset['vocab_size']} but the student "
            f"has {student['vocab_size']}: KD needs the same tokenizer/vocab.")
    spec = student['dims_spec']
    if spec['kv_heads'] < spec['heads']:               # GQA: cut whole kv groups
        hidden, heads, kv_heads, inter = _gqa_dims(**spec, n_levels=n_levels, min_frac=min_frac)
    else:                                              # MHA: unchanged (the 160M runs)
        hidden, heads, kv_heads, inter = _flex_llama_dims(**spec, n_levels=n_levels, min_frac=min_frac)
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
            rope_scaling=student.get('rope_scaling'),
            pretrained_hf_model=student_path or student['hf_model'],
        ),
        HydraLLMTrainingContext(
            kd_weight=kd_weight, kd_temperature=2.0, kd_loss_type=kd_loss_type,
            z_loss_alpha=1e-5, level_weights=level_weights, sampling_seed=42,
            level_selection=level_selection, levels_per_step=levels_per_step,
            teacher_hf_model=teacher_preset['hf_model'], tokenizer_name=student['hf_model'],
            dataset='fineweb-edu-memmap', data_dir=data_dir,
            max_seq_length=SEQ_LEN, batch_size=batch_size,
            num_levels_per_step=levels_per_step,    # only used for the W&B config record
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
    # MatTA-style teaching assistant (added 2026-12-10): the same run as ..._reordered_hydra (TinyLlama
    # teacher, reordered student, one weighted level per step) PLUS, for every narrower level,
    # ta_weight x KL(full width || level) at T = 1 with the full width detached (MatTA's L_D). The TA
    # term is off for the first 2,000 steps (10%) and ramps in linearly over the next 2,000.
    # MatTA gives no weights: 0.1 (= the teacher's weight) and 0.5 are our choice.
    'hydrallm.kd_tinyllama_reordered_hydra_ta01': make_hydrallm(
        student_path=REORDERED_HYDRA_DIR, ta_weight=0.1, ta_temperature=1.0,
        ta_start_step=2000, ta_ramp_steps=2000,
        wandb_project_name='HydraLLM_160m_kd_tinyllama_reordered_hydra_ta01'),
    'hydrallm.kd_tinyllama_reordered_hydra_ta05': make_hydrallm(
        student_path=REORDERED_HYDRA_DIR, ta_weight=0.5, ta_temperature=1.0,
        ta_start_step=2000, ta_ramp_steps=2000,
        wandb_project_name='HydraLLM_160m_kd_tinyllama_reordered_hydra_ta05'),
    # CONTROL for the TA runs (added 2026-12-12): the same run as ..._reordered_hydra but with teacher
    # weight 0.5 instead of 0.1 and NO TA term. Answers: does ..._ta05 gain because the signal comes from
    # the TA, or just because the small widths get more distillation signal in total?
    'hydrallm.kd05_tinyllama_reordered_hydra': make_hydrallm(
        student_path=REORDERED_HYDRA_DIR, kd_weight=0.5,
        wandb_project_name='HydraLLM_160m_kd05_tinyllama_reordered_hydra'),
    # fixed full-width model, no teacher, same data/steps/LR (proposal config 1)
    'hydrallm.fixed': make_hydrallm(
        n_levels=1, kd_weight=0.0, wandb_project_name='HydraLLM_160m_fixed'),
}


def make_hydrallm_1b(**kwargs) -> TrainerBuilder:
    """HydraLLM recipe, Llama-3.2-1B student (reordered the authors' way unless student_path is
    given), Llama-3.1-8B teacher, Llama-3 corpus, 6 sequences per GPU in micro-batches of 1."""
    kwargs.setdefault('teacher', TEACHER_8B)
    kwargs.setdefault('student_path', REORDERED_HYDRA_DIR_1B)
    kwargs.setdefault('micro_batch_size', MICRO_BATCH_1B)
    return make_hydrallm(student=STUDENT_1B, data_dir=DATA_DIR_1B, **kwargs)


HYDRALLM_1B_CONFIGS = {
    # main run (proposal config 3): slimmable 1B + forward KD from the 8B teacher, reordered first
    # (run hydrallm/reorder_hydra_1b.sh first)
    'hydrallm1b.kd_llama8b_reordered_hydra': make_hydrallm_1b(
        wandb_project_name='HydraLLM_1b_kd_llama8b_reordered_hydra'),
    # slimmable, no teacher (proposal config 2)
    'hydrallm1b.nokd_reordered_hydra': make_hydrallm_1b(
        kd_weight=0.0, wandb_project_name='HydraLLM_1b_nokd_reordered_hydra'),
    # same-size teacher: a frozen copy of the original Llama-3.2-1B (the paper's text recipe)
    'hydrallm1b.kd_samesize_reordered_hydra': make_hydrallm_1b(
        teacher=STUDENT_1B, wandb_project_name='HydraLLM_1b_kd_samesize_reordered_hydra'),
    # fixed full-width 1B, no teacher, same data/steps/LR (proposal config 1); no reordering needed
    'hydrallm1b.fixed': make_hydrallm_1b(
        n_levels=1, kd_weight=0.0, student_path=None, wandb_project_name='HydraLLM_1b_fixed'),
    # 5 WIDTHS, 3 TRAINED PER STEP (smallest + largest + 1 random middle width, the same on every
    # GPU; gradients of the 3 summed). Proposal: 5 capacities at 20/40/60/80/100%. Whole kv groups
    # 2/3/5/6/8 of 8 -> heads 8/12/20/24/32, hidden 512/768/1280/1536/2048 (25/37.5/62.5/75/100%),
    # MLP 1664/3264/4928/6528/8192 (20/40/60/80/100%). ~2-3x the student compute per step of the
    # one-width runs (the teacher still runs once per step).
    'hydrallm1b.kd_llama8b_reordered_hydra_5w_sandwich3': make_hydrallm_1b(
        n_levels=5, min_frac=0.2, level_selection='sandwich', levels_per_step=3,
        wandb_project_name='HydraLLM_1b_kd_llama8b_reordered_hydra_5w_sandwich3'),
    'hydrallm1b.nokd_reordered_hydra_5w_sandwich3': make_hydrallm_1b(
        n_levels=5, min_frac=0.2, level_selection='sandwich', levels_per_step=3, kd_weight=0.0,
        wandb_project_name='HydraLLM_1b_nokd_reordered_hydra_5w_sandwich3'),
    # main run + MatTA TA term (the full width teaches the narrower widths), same settings as the
    # 160M hydrallm.kd_tinyllama_reordered_hydra_ta01 / _ta05 runs: T = 1, off for 2,000 steps, ramp
    # over 2,000. Costs ~5% more than the main run (one extra no-grad forward of the full width on
    # the steps that train a narrower width). Use the weight that worked best on 160M.
    'hydrallm1b.kd_llama8b_reordered_hydra_ta01': make_hydrallm_1b(
        ta_weight=0.1, ta_temperature=1.0, ta_start_step=2000, ta_ramp_steps=2000,
        wandb_project_name='HydraLLM_1b_kd_llama8b_reordered_hydra_ta01'),
    'hydrallm1b.kd_llama8b_reordered_hydra_ta05': make_hydrallm_1b(
        ta_weight=0.5, ta_temperature=1.0, ta_start_step=2000, ta_ramp_steps=2000,
        wandb_project_name='HydraLLM_1b_kd_llama8b_reordered_hydra_ta05'),
    # optional ablation: 8B teacher WITHOUT reordering (does reordering still matter at 1B?)
    'hydrallm1b.kd_llama8b': make_hydrallm_1b(
        student_path=None, wandb_project_name='HydraLLM_1b_kd_llama8b'),
}
HYDRALLM_CONFIGS.update(HYDRALLM_1B_CONFIGS)

for _name, _builder in HYDRALLM_CONFIGS.items():
    CONFIGS['flexllama'][_name] = _builder
