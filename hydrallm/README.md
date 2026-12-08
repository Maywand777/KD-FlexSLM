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

## Not measured yet
GPU memory at 6 x 2048 tokens per GPU with a 1.1B teacher (lower `batch_size` in
`make_hydrallm` if it runs out of memory, and raise GPUs/accumulation to keep 49,152 tokens/step),
speed, SBU cost, and whether the student/teacher TinyLlama checkpoint
(`TinyLlama/TinyLlama-1.1B-Chat-v1.0`, from `TEACHER_PRESETS`) is the best teacher: a base model
would be more natural for web text.
