"""
Checks the kd_loss_type option of FlexLMKDTrainer ('forward' = original loss,
'reverse' = reverse KL), on a tiny model on CPU. Run from the repo root:

    python -m test.test_reverse_kd
"""
import types

import torch
import torch.nn.functional as F

from networks.flexllama import FlexLLaMAConfig
from training import FlexLMKDTrainer
from training.training_memopt import MemOptFlexLMKDTrainer
from config.experiments import CONFIGS, LLaMAKDTrainingContext

VOCAB = 512
T = 2.0


def make_config():
    return FlexLLaMAConfig(
        vocab_size=VOCAB, max_seq_length=32, num_layers=3,
        hidden_dims=(32, 64, 96), num_heads=(4, 8, 12), num_kv_heads=(4, 8, 12),
        intermediate_dims=(64, 128, 192), tie_embeddings=False,
    )


def make_trainer(trainer_cls=FlexLMKDTrainer, **ctx_kwargs):
    ctx = LLaMAKDTrainingContext(kd_lambda=0.5, kd_temperature=T, epochs=1,
                                 wandb_project_name=None, **ctx_kwargs)
    torch.manual_seed(0)
    module = trainer_cls(make_config(), ctx)
    torch.manual_seed(123)
    teacher = torch.nn.Sequential(torch.nn.Embedding(VOCAB, 32), torch.nn.Linear(32, VOCAB))
    object.__setattr__(module, '_teacher',
                       lambda ids, _t=teacher: types.SimpleNamespace(logits=_t(ids)))
    logged = {}
    module.log = lambda name, val, **kw: logged.__setitem__(name, float(val.detach()))
    module.optimizers = lambda: types.SimpleNamespace(
        zero_grad=lambda: module.zero_grad(set_to_none=True), step=lambda: None)
    module.manual_backward = lambda loss, **kw: loss.backward(**kw)
    module.train()
    return module, logged, teacher


def reference_kl(module, teacher, input_ids, level, kind):
    """Independent calculation of the KD loss, straight from the definitions."""
    with torch.no_grad():
        module.submodel.set_level_use(level)
        log_s = F.log_softmax(module(input_ids)[:, :-1] / T, dim=-1).reshape(-1, VOCAB)
        log_t = F.log_softmax(teacher(input_ids)[:, :-1] / T, dim=-1).reshape(-1, VOCAB)
        if kind == 'forward':   # KL(teacher || student)
            kl = F.kl_div(log_s, log_t, log_target=True, reduction="batchmean")
        else:                   # KL(student || teacher)
            kl = F.kl_div(log_t, log_s, log_target=True, reduction="batchmean")
    return float(kl) * T ** 2


torch.manual_seed(7)
ids = torch.randint(0, VOCAB, (4, 16))
batch = (ids, ids)
results = {}

for kind, kwargs in [('forward', {}), ('reverse', {'kd_loss_type': 'reverse'})]:
    module, logged, teacher = make_trainer(**kwargs)
    module._step(batch, "train")
    print(f"\n=== kd_loss_type={kind} ===")
    for level in range(3):
        got = logged[f"train_level{level}_kl_loss"]
        want = reference_kl(module, teacher, ids, level, kind)
        assert abs(got - want) < 1e-4 * max(1.0, abs(want)), f"level {level}: {got} vs {want}"
        assert got >= 0, f"level {level}: KL must not be negative, got {got}"
        print(f"  level {level}: kl_loss={got:.6f}  reference={want:.6f}  OK")
    grads = [p.grad for p in module.submodel.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), "missing or non-finite gradients"
    print(f"  gradients: {len(grads)} tensors, all finite")
    results[kind] = [logged[f"train_level{l}_kl_loss"] for l in range(3)]

assert all(abs(f - r) > 1e-6 for f, r in zip(results['forward'], results['reverse'])), \
    "forward and reverse gave the same loss - the option has no effect"
print("\nforward and reverse losses differ, as they should")

# A wrong value must fail, not silently fall back to forward.
module, _, _ = make_trainer(kd_loss_type='revers')
try:
    module._step(batch, "train")
    raise AssertionError("a misspelled kd_loss_type was accepted")
except ValueError as e:
    print(f"misspelled value rejected: {e}")

# The memory-saving trainer has no reverse loss yet and must say so.
module, _, _ = make_trainer(MemOptFlexLMKDTrainer, kd_loss_type='reverse')
try:
    module._step(batch, "train")
    raise AssertionError("memopt trainer accepted reverse KD")
except NotImplementedError as e:
    print(f"memopt trainer rejects reverse KD: {e}")

# The new config differs from the forward one only in the loss type (and W&B name).
fwd = CONFIGS['flexllama']['fineweb.kd_lambda05']
rev = CONFIGS['flexllama']['fineweb.kd_lambda05_reverse']
assert getattr(fwd.training_context, 'kd_loss_type', 'forward') == 'forward'
assert rev.training_context.kd_loss_type == 'reverse'
assert fwd.training_method is rev.training_method is FlexLMKDTrainer
assert fwd.model_config == rev.model_config, "model configs differ"
for field in ('kd_lambda', 'kd_temperature', 'epochs', 'patience', 'teacher_hf_model',
              'num_levels_per_step', 'warmup_epochs'):
    a, b = getattr(fwd.training_context, field), getattr(rev.training_context, field)
    assert a == b, f"{field}: {a} vs {b}"
assert fwd.training_context.loader_function.keywords == rev.training_context.loader_function.keywords
print("config fineweb.kd_lambda05_reverse = fineweb.kd_lambda05 + reverse loss: OK")

print("\nALL REVERSE-KD CHECKS PASSED")
