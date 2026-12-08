"""
[Thesis, added 2026-11-18] Checks for the memmap data path additions, on CPU, no network:

  1. --doc-separator logic (bos / eos / none, GPT-2 style tokenizer without BOS),
  2. the new 160M "lrfix" configs resolve, use memmap + the per-step LR, and differ from each
     other only in what they should,
  3. a whole (tiny) memmap loader -> trainer step -> per-step scheduler chain works, and the
     scheduler length matches the number of batches the loader gives.

Run from the repo root:   python -m test.test_data_path
"""
import json
import os
import tempfile
import types

import numpy as np
import torch

import utils
from config.experiments import CONFIGS, LLaMAKDTrainingContext
from data.prepare_fineweb import add_separator, separator_id
from networks.flexllama import FlexLLaMAConfig
from training import FlexLMKDTrainer

# ---- 1. document separators -------------------------------------------------------------
llama_like = types.SimpleNamespace(bos_token_id=1, eos_token_id=2)
gpt2_like = types.SimpleNamespace(bos_token_id=None, eos_token_id=50256)
nothing = types.SimpleNamespace(bos_token_id=None, eos_token_id=None)

assert separator_id(llama_like, "none") is None
assert separator_id(llama_like, "bos") == 1 and separator_id(llama_like, "eos") == 2
assert separator_id(gpt2_like, "bos") == 50256, "no BOS -> falls back to EOS"
try:
    separator_id(nothing, "eos")
    raise AssertionError("tokenizer without any special token was accepted")
except ValueError:
    pass
assert add_separator([5, 6, 7], "none", None) == [5, 6, 7]
assert add_separator([5, 6, 7], "bos", 1) == [1, 5, 6, 7]
assert add_separator([5, 6, 7], "eos", 2) == [5, 6, 7, 2]
print("document separators: none / bos / eos / GPT-2-style fallback / missing token  OK")

# ---- 2. the new configs ------------------------------------------------------------------
names = ["fineweb_mm.pretrained_lrfix", "fineweb_mm.kd_lambda05_lrfix",
         "fineweb_mm.kd_lambda05_reverse_lrfix", "fineweb_mm.kd_lambda05_lrfix_lr1e4"]
cfgs = {n: CONFIGS["flexllama"][n] for n in names}
for n, tb in cfgs.items():
    c = tb.training_context
    assert c.loader_function.func is utils.load_fineweb_edu_memmap, n
    assert c.lr_schedule == "step" and c.epochs == 1, n
    assert tb.model_config.pretrained_hf_model == "JackFram/llama-160m", n
    assert tuple(tb.model_config.hidden_dims) == (256, 512, 768), n
print("4 lrfix configs: memmap loader, lr_schedule='step', 1 epoch, 3 levels  OK")
fwd, rev, low = (cfgs["fineweb_mm.kd_lambda05_lrfix"].training_context,
                 cfgs["fineweb_mm.kd_lambda05_reverse_lrfix"].training_context,
                 cfgs["fineweb_mm.kd_lambda05_lrfix_lr1e4"].training_context)
assert fwd.kd_loss_type == "forward" and rev.kd_loss_type == "reverse"
assert fwd.learning_rate == rev.learning_rate == 3e-4 and low.learning_rate == 1e-4
assert fwd.kd_lambda == rev.kd_lambda == low.kd_lambda == 0.5
print("forward / reverse differ only in the loss; lr1e4 only in the LR  OK")
# old configs untouched
old = CONFIGS["flexllama"]["fineweb.kd_lambda05"].training_context
assert old.lr_schedule == "epoch" and old.learning_rate == 3e-4
print("old config fineweb.kd_lambda05 still on the epoch schedule  OK")

# ---- 2b. the 5-level configs: min + max + one random middle level per step -------------------
five = ["fineweb_mm.pretrained_5L20_lrfix", "fineweb_mm.kd_lambda05_5L20_lrfix",
        "fineweb_mm.kd_lambda05_reverse_5L20_lrfix"]
for n in five:
    tb = CONFIGS["flexllama"][n]
    assert tuple(tb.model_config.hidden_dims) == (128, 320, 448, 640, 768), tb.model_config.hidden_dims
    assert tb.training_context.num_levels_per_step == 3 and tb.training_context.lr_schedule == "step", n
assert len(CONFIGS["flexllama"]["fineweb_mm.fixed_lrfix"].model_config.hidden_dims) == 1
assert CONFIGS["flexllama"]["fineweb_mm.kd_lambda05_reverse_5L20_lrfix"].training_context.kd_loss_type == "reverse"
print("5-level configs: widths 128/320/448/640/768, 3 levels per step, fixed baseline has 1 level  OK")

tiny5 = FlexLLaMAConfig(vocab_size=64, max_seq_length=16, num_layers=1, hidden_dims=(8, 16, 24, 32, 40),
                        num_heads=(1, 2, 3, 4, 5), num_kv_heads=(1, 2, 3, 4, 5),
                        intermediate_dims=(16, 32, 48, 64, 80))
ctx5 = LLaMAKDTrainingContext(wandb_project_name=None, num_levels_per_step=3)
gpu_a = FlexLMKDTrainer(tiny5, ctx5)   # two separate copies of the model, like two GPUs
gpu_b = FlexLMKDTrainer(tiny5, ctx5)
assert gpu_a._level_sampling_step() == 0, "without a Trainer the step number must be 0"
counts = {1: 0, 2: 0, 3: 0}
for step in range(300):
    gpu_a._level_sampling_step = lambda s=step: s
    gpu_b._level_sampling_step = lambda s=step: s
    levels_a, levels_b = gpu_a._select_levels("train"), gpu_b._select_levels("train")
    assert levels_a == levels_b, f"step {step}: GPUs disagree {levels_a} vs {levels_b}"
    assert len(levels_a) == 3 and 0 in levels_a and 4 in levels_a, levels_a
    counts[(set(levels_a) - {0, 4}).pop()] += 1
assert all(60 <= c <= 140 for c in counts.values()), f"middle levels not drawn evenly: {counts}"
assert gpu_a._select_levels("val") == [0, 1, 2, 3, 4], "validation must cover every level"
print(f"level sampling: two 'GPUs' agree at all 300 steps; always {{0, 4}} + one middle level, "
      f"drawn {counts} times; validation uses all 5  OK")

# ---- 3. loader -> trainer step -> scheduler -----------------------------------------------
VOCAB, SEQ, BATCH = 128, 32, 4
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:   # Windows keeps memmaps locked
    for split, n in (("train", 40_000), ("val", 4_000)):
        (np.arange(n) % VOCAB).astype(np.uint16).tofile(os.path.join(d, f"{split}.bin"))
    json.dump({"tokenizer": "fake", "vocab_size": VOCAB, "dtype": "uint16",
               "train_tokens": 40_000, "val_tokens": 4_000}, open(os.path.join(d, "meta.json"), "w"))
    train, val, test = utils.load_fineweb_edu_memmap(
        max_seq_length=SEQ, batch_size=BATCH, num_workers=0, data_dir=d, val_batches=2, test_batches=2)
    n_batches = len(train)
    assert n_batches == 40_000 // SEQ // BATCH

    ctx = LLaMAKDTrainingContext(kd_lambda=0.5, epochs=1, patience=5, wandb_project_name=None,
                                 lr_schedule="step", warmup_frac=0.1, learning_rate=3e-4)
    cfg = FlexLLaMAConfig(vocab_size=VOCAB, max_seq_length=SEQ, num_layers=1, hidden_dims=(16, 32),
                          num_heads=(2, 4), num_kv_heads=(2, 4), intermediate_dims=(32, 64))
    m = FlexLMKDTrainer(cfg, ctx)
    m._total_steps_hint = n_batches
    conf = m.configure_optimizers()
    opt, sched = conf["optimizer"], conf["lr_scheduler"]["scheduler"]
    m.optimizers = lambda: opt
    m.lr_schedulers = lambda: sched
    m.log = lambda *a, **k: None
    m.manual_backward = lambda loss, **kw: loss.backward(**kw)
    teacher = torch.nn.Sequential(torch.nn.Embedding(VOCAB, 16), torch.nn.Linear(16, VOCAB))
    object.__setattr__(m, "_teacher", lambda ids: types.SimpleNamespace(logits=teacher(ids)))
    m.train()
    lrs = []
    for i, batch in enumerate(train):
        m._step(batch, "train")
        lrs.append(opt.param_groups[0]["lr"])
        m.on_train_batch_end(None, batch, i)
    assert len(lrs) == n_batches
    assert abs(max(lrs) - 3e-4) < 1e-9, "peak LR must be reached"
    assert lrs[-1] < 0.5e-4, f"LR must have decayed by the last batch, got {lrs[-1]}"
    print(f"loader ({n_batches} batches) -> KD step -> per-step scheduler: LR {lrs[0]:.1e} -> "
          f"peak {max(lrs):.1e} -> {lrs[-1]:.1e}  OK")

print("\nALL DATA-PATH CHECKS PASSED")
