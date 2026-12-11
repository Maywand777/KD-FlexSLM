# HydraLLM recipe on FlexSLM (separate from the original code)

Everything in this folder is new. **No file outside `hydrallm/` was changed**; the original
trainer/configs are only imported. Source: Kemme et al., *HydraLLM*, arXiv 2610.23455, Table 9
(text column) and Sections 3.2 / 4.1 / B.2.

## What is copied, and where

| HydraLLM | Here |
|---|---|
| one width k per step, weights [1,1,1,3] | `trainer.py` `_select_levels` (RNG seeded by step, same on every GPU) |
| loss CE + 1e-5 z-loss + 0.1 x KD (forward KL, T=2), CE weight 1 | `trainer.py` `_step` |
| grad clip 1.0, AdamW lr 3e-4 wd 0.1, cosine, warmup 1%, bf16, seed 42, 20k steps | `configs.py` (optimizer and schedule are the existing ones) |
| 4 widths = 25/50/75/100% of heads | 192/384/576/768 hidden, 3/6/9/12 heads |
| EOS between documents | `prepare_data.sh` (`--doc-separator eos`) |
| output head sliced from one shared head | smaller levels' heads initialised from the full head's prefix (`head_init='slice'`); NOT true sharing |
| importance reordering (magnitude + CETT) | `reorder.py`, optional (`*_reordered` configs) |
| frozen teacher | TinyLlama-1.1B (bigger than the student, as the supervisor asked) |

## Deliberate differences
* Student 160M (llama-160m), not Gemma 3 270M. Teacher TinyLlama-1.1B (same 32k tokenizer).
* Sequence length 2048, batch 4 GPUs x 6: **49,152 tokens/step, same as HydraLLM** (3072 x 16).
  Forced: both Llama checkpoints were trained with a 2048 context.
* Cosine goes to 0 (HydraLLM does not say). MHA (12 KV heads), not MQA.
* Extras for the thesis: `kd_loss_type='reverse'`, `kd_weight=0` (no teacher).

## Order of work (Snellius, from the repo root)
```
sbatch hydrallm/prepare_data.sh                       # 1. corpus, ~15 min
sbatch hydrallm/reorder.sh                            # 2. only for *_reordered configs
sbatch hydrallm/train.sh flexllama,hydrallm.kd_tinyllama   # 3. training, 4 x A100
sbatch hydrallm/eval.sh  flexllama,hydrallm.kd_tinyllama   # 4. lm-eval
```
Local check (CPU): `python -m hydrallm.test_hydrallm` (from `FlexSLM-main`).

## MatTA-style teaching assistant on 160M (added 2026-12-10)
`hydrallm.kd_tinyllama_reordered_hydra_ta01` / `_ta05` = `kd_tinyllama_reordered_hydra` plus MatTA's L_D for every
narrower level: ta_weight x KL(full width || level) at T = 1, full width detached (one extra no-grad forward pass).
Off for 2,000 steps, linear ramp over the next 2,000. Sampling and all other losses unchanged.
`ta_level` can point at a middle level instead (an in-place middle-sized TA).
```
sbatch hydrallm/train.sh flexllama,hydrallm.kd_tinyllama_reordered_hydra_ta01
sbatch hydrallm/eval.sh  flexllama,hydrallm.kd_tinyllama_reordered_hydra_ta01
```
Control: `hydrallm.kd05_tinyllama_reordered_hydra` = `kd_tinyllama_reordered_hydra` with teacher weight 0.5 and
no TA term. It tests whether a TA gain comes from the TA or just from more distillation signal in total.

Results (160M, one seed each; Word-PPL on WikiText / LAMBADA-PPL, lower is better):

| width | D (teacher 0.1) | ta01 (+TA 0.1) | ta05 (+TA 0.5) | kd05 (teacher 0.5, no TA) |
|---|---|---|---|---|
| L0 | 184.7 / 6312 | 183.2 / 5673 | **175.1** / 5935 | 192.3 / 7819 |
| L1 | 91.4 / 874 | 90.0 / 866 | **86.2 / 764** | 91.5 / 1031 |
| L2 | 58.4 / 213 | 57.9 / 209 | **56.5 / 197** | 58.2 / 244 |
| L3 (full) | **39.9** / 79.4 | 40.0 / **79.3** | 40.4 / 79.7 | 40.1 / 89.4 |

The TA term helps the narrower widths (3-6% Word-PPL, 6-13% LAMBADA-PPL at weight 0.5) at a small cost for the full
width; more teacher weight without TA makes every width worse. HellaSwag / PIQA / ARC-easy move by about 1 point or
less (noise at this size).

## 1B student + 8B teacher (added 2026-12-10)
Student `meta-llama/Llama-3.2-1B`, teacher `meta-llama/Llama-3.1-8B` (same 128k Llama-3 tokenizer), same
recipe as above. Llama-3.2-1B has grouped kv heads (32 query, 8 kv), so:
* widths cut whole kv groups (`configs._gqa_dims`): heads 8/16/24/32, kv heads 2/4/6/8, hidden
  512/1024/1536/2048, MLP 2048/4096/6144/8192; every query head keeps its pretrained kv head;
* `reorder.py` ranks kv groups (sum of their query heads' CETT) and the heads inside each group.

Configs: `hydrallm1b.kd_llama8b_reordered_hydra` (main), `hydrallm1b.nokd_reordered_hydra`,
`hydrallm1b.kd_samesize_reordered_hydra`, `hydrallm1b.fixed`, `hydrallm1b.kd_llama8b` (no reordering).
With the MatTA TA term (same settings as the 160M `_ta01` / `_ta05` runs, ~5% extra cost):
`hydrallm1b.kd_llama8b_reordered_hydra_ta01`, `hydrallm1b.kd_llama8b_reordered_hydra_ta05`.
5 widths, 3 trained per step (smallest + largest + one random middle width, seeded by step so all
GPUs agree; `level_selection='sandwich'`, `levels_per_step=3`): `hydrallm1b.kd_llama8b_reordered_hydra_5w_sandwich3`,
`hydrallm1b.nokd_reordered_hydra_5w_sandwich3`. Widths: hidden 512/768/1280/1536/2048, MLP 20/40/60/80/100%.
```
hf auth login                                     # once, after source scripts/snellius/env.sh (gated models)
sbatch hydrallm/prepare_data_1b.sh                        # 1. Llama-3 corpus
sbatch hydrallm/reorder_hydra_1b.sh                       # 2. reordered student
sbatch --time=00:30:00 hydrallm/train_1b.sh flexllama,hydrallm1b.kd_llama8b_reordered_hydra   # 3a. timing
sbatch hydrallm/train_1b.sh flexllama,hydrallm1b.kd_llama8b_reordered_hydra                   # 3b. full run, 4 x H100
sbatch -p gpu_h100 --cpus-per-task=16 hydrallm/eval.sh flexllama,hydrallm1b.kd_llama8b_reordered_hydra
```

## Not measured yet
GPU memory at 6 x 2048 tokens per GPU with a 1.1B teacher (lower `batch_size` in
`make_hydrallm` if it runs out of memory, and raise GPUs/accumulation to keep 49,152 tokens/step),
speed, SBU cost, and whether the student/teacher TinyLlama checkpoint
(`TinyLlama/TinyLlama-1.1B-Chat-v1.0`, from `TEACHER_PRESETS`) is the best teacher: a base model
would be more natural for web text.

## Multi-GPU hang right after the sanity check (fixed 2026-12-11)
Several 4-GPU runs stopped at 0/20000 right after "Sanity Checking": one rank never got its first training batch
and the others waited until the 30-min NCCL timeout. `utils.load_fineweb_edu_memmap` now starts DataLoader workers
with `forkserver` (instead of `fork` inside a process that already runs CUDA/NCCL/W&B threads) and keeps them alive
(`persistent_workers=True`). If a run is still on "Sanity Checking" after ~10 minutes, `scancel` and resubmit.
