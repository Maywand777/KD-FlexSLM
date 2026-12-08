"""
[Thesis, added 2026-11-18] Does a ~1B student + 7/8B teacher fit on ONE GPU?

Same method as scripts/bench_memopt.py (run a few real KD training steps with random
data, report peak GPU memory, catch OOM), but for the thesis model pairs:

  A) TinyLlama-1.1B student + Llama-2-7B teacher      (works with today's code)
  B) Llama-3.2-1B  student + Llama-3.1-8B teacher     (dims written from memory, see below)

Peak memory depends only on the shapes, not on the weight values, so the teacher is
built from a hard-coded config with random weights directly on the GPU. That means
no download and no Hugging Face access request is needed to run this.

Per-GPU peak is what decides whether a config fits (DDP replicates the student,
optimizer AND teacher on every GPU, so 4 GPUs do not add memory).

Run via scripts/snellius/bench_fit.sh (sbatch), not directly.
Llama-3 dims (layers/hidden/heads/kv/intermediate) are from memory; the real
numbers can be checked with scripts/llama_model_param_fetch.py once access is granted.
"""
import gc
import sys
import types

import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from config import experiments
from scripts.bench_memopt import instrument

SEQ_LEN = 1024
N_LEVELS = 5          # the thesis plan: 100/80/60/40/20 %

# Teacher architectures (random weights, bf16 like the real teacher in training.py).
TEACHERS = {
    "llama2-7b": LlamaConfig(
        vocab_size=32000, hidden_size=4096, num_hidden_layers=32, num_attention_heads=32,
        num_key_value_heads=32, intermediate_size=11008),
    "llama3.1-8b": LlamaConfig(
        vocab_size=128256, hidden_size=4096, num_hidden_layers=32, num_attention_heads=32,
        num_key_value_heads=8, intermediate_size=14336),
}

# Student dims for the Llama-3 pair. Since 2026-11-18 the llama3.2-1b preset in
# config/experiments.py already holds these same values (plus its RoPE scaling), so this
# only makes sure the benchmark uses them even if the preset is edited later.
experiments.TEACHER_PRESETS["llama3.2-1b"].update(
    num_layers=16, rope_theta=500000.0, rms_norm_eps=1e-5, tie_embeddings=True,
    qkv_bias=False, dims_spec=dict(hidden=2048, heads=32, kv_heads=8, intermediate=8192))


def build(student, teacher, memopt):
    kwargs = dict(n_levels=N_LEVELS, min_frac=0.2, kd_teacher=teacher_key[teacher],
                  kd_lambda=0.5, kd_temperature=2.0, epochs=1)
    if memopt:
        kwargs.update(memory_optimized=True, loss_chunk_size=512)
    return experiments.make_flexllama_warmstart_kd(student, **kwargs)


teacher_key = {"llama2-7b": "llama2-7b", "llama3.1-8b": "llama3.1-8b"}


def run(student, teacher, memopt, batch_size, steps=3):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    tb = build(student, teacher, memopt)
    model_config, ctx = tb.model_config, tb.training_context

    trainer = instrument(tb.training_method(model_config, ctx))
    trainer.cuda().train()

    def random_teacher():
        with torch.device("cuda"):
            t = AutoModelForCausalLM.from_config(TEACHERS[teacher], dtype=torch.bfloat16)
        t.eval()
        for p in t.parameters():
            p.requires_grad_(False)
        return t
    trainer._load_teacher = random_teacher     # instead of downloading the real teacher
    trainer._ensure_teacher()

    if getattr(ctx, "activation_checkpointing", False):
        from training.training_memopt import enable_activation_checkpointing
        enable_activation_checkpointing(trainer.submodel)

    opt = torch.optim.AdamW(trainer.submodel.parameters(), lr=1e-5)
    trainer.optimizers = lambda: types.SimpleNamespace(
        zero_grad=lambda: opt.zero_grad(set_to_none=True), step=opt.step)

    after_load = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    ok, err = True, None
    try:
        for _ in range(steps):
            ids = torch.randint(0, model_config.vocab_size, (batch_size, SEQ_LEN), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                trainer._step((ids, ids), "train")
            torch.cuda.synchronize()
    except torch.OutOfMemoryError as e:
        ok, err = False, str(e).split("\n")[0]
    peak = torch.cuda.max_memory_allocated() / 2**30
    del trainer, opt
    gc.collect(); torch.cuda.empty_cache()
    return ok, after_load, peak, err


if __name__ == "__main__":
    cap = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU: {torch.cuda.get_device_name(0)}  capacity: {cap:.1f} GiB  "
          f"levels: {N_LEVELS}  seq_len: {SEQ_LEN}\n", flush=True)

    cases = []
    for pair in (("tinyllama-1.1b", "llama2-7b"), ("llama3.2-1b", "llama3.1-8b")):
        for memopt in (False, True):
            for bs in (8, 4, 2, 1):
                cases.append((pair[0], pair[1], memopt, bs))
    if len(sys.argv) > 1 and sys.argv[1] == "quick":   # one pair, memopt only
        cases = [c for c in cases if c[2]]

    print(f"{'student + teacher':<34} {'trainer':<8} {'bs':>3}  {'result':<6} {'static':>9} {'peak':>9}")
    print("-" * 80)
    for student, teacher, memopt, bs in cases:
        ok, static, peak, err = run(student, teacher, memopt, bs)
        print(f"{student + ' + ' + teacher:<34} {'memopt' if memopt else 'normal':<8} {bs:>3}  "
              f"{'OK' if ok else 'OOM':<6} {static:>6.1f} GiB {peak:>6.1f} GiB", flush=True)
        if err:
            print(f"    -> {err}", flush=True)
    print("\ndone")
