"""
[Thesis, added 2026-11-18] Checks the per-step learning-rate schedule (lr_schedule='step')
and that the default ('epoch', the original behaviour) is unchanged. CPU, tiny model.

Run from the repo root:   python -m test.test_lr_schedule
"""
import types

import torch
from torch.optim.lr_scheduler import SequentialLR

from config.experiments import LLaMAKDTrainingContext
from networks.flexllama import FlexLLaMAConfig
from training import FlexLMKDTrainer

LR, MIN_LR, TOTAL = 3e-4, 1e-5, 1000


def ctx(**kw):
    return LLaMAKDTrainingContext(kd_lambda=0.5, epochs=10, wandb_project_name=None, **kw)


def lr_curve(context, total=TOTAL):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = context.make_optimizer(types.SimpleNamespace(parameters=lambda: [p]))
    sched = context.make_scheduler(opt, total_steps=total)
    out = []
    for _ in range(total):
        out.append(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
    return out


# ---- the curve itself ---------------------------------------------------------------
curve = lr_curve(ctx(lr_schedule='step', warmup_frac=0.05))
warm = int(0.05 * TOTAL)
assert curve[0] < 0.05 * LR, f"first step should be tiny, got {curve[0]}"
assert all(a < b for a, b in zip(curve[:warm], curve[1:warm])), "warmup must rise every step"
assert abs(max(curve) - LR) < 1e-9, f"peak must be the base LR, got {max(curve)}"
assert all(a >= b for a, b in zip(curve[warm:], curve[warm + 1:])), "must only decay after warmup"
assert abs(curve[-1] - MIN_LR) < 5e-7, f"must end near min LR, got {curve[-1]}"
# the old bug: LR constant at 3e-5 for a whole epoch. Here every step differs during warmup
# and the LR is already at its peak after 5% of the run, not after 2 of 10 epochs.
print(f"per-step curve: start {curve[0]:.1e}, peak {max(curve):.1e} at step {curve.index(max(curve))}, "
      f"end {curve[-1]:.1e}  OK")

# ---- default is unchanged ------------------------------------------------------------
default = ctx()
assert default.lr_schedule == 'epoch'
p = torch.nn.Parameter(torch.zeros(1))
opt = default.make_optimizer(types.SimpleNamespace(parameters=lambda: [p]))
assert isinstance(default.make_scheduler(opt), SequentialLR), "default scheduler changed"
assert opt.param_groups[0]['lr'] == 3e-4 or abs(opt.param_groups[0]['lr'] - 3e-5) < 1e-12
print("default lr_schedule='epoch' still builds the original SequentialLR  OK")

# ---- the trainer steps the scheduler per batch (and not per epoch) in step mode -------
def tiny_trainer(context, total_steps_hint=None):
    cfg = FlexLLaMAConfig(vocab_size=64, max_seq_length=16, num_layers=1, hidden_dims=(16, 32),
                          num_heads=(2, 4), num_kv_heads=(2, 4), intermediate_dims=(32, 64))
    m = FlexLMKDTrainer(cfg, context)
    if total_steps_hint:
        m._total_steps_hint = total_steps_hint   # what finetune() provides for streaming loaders
    cfgs = m.configure_optimizers()
    opt, sched = cfgs['optimizer'], cfgs['lr_scheduler']['scheduler']
    m.optimizers = lambda: opt
    m.lr_schedulers = lambda: sched
    m.log = lambda *a, **k: None
    return m, opt


m, opt = tiny_trainer(ctx(lr_schedule='step', warmup_frac=0.1), total_steps_hint=100)
seen = []
for step in range(30):
    seen.append(opt.param_groups[0]['lr'])
    m.on_train_batch_end(None, None, step)
assert all(a < b for a, b in zip(seen[:10], seen[1:10])), "LR must rise at every batch during warmup"
assert abs(seen[10] - LR) < 1e-9, f"peak should be reached after warmup (10 steps), got {seen[10]}"
before = opt.param_groups[0]['lr']
m.on_train_epoch_end()
assert opt.param_groups[0]['lr'] == before, "in step mode the end of an epoch must not step the scheduler"
print("trainer: scheduler steps per batch, not per epoch  OK")

# the original behaviour: batches do not touch the scheduler, epoch end does
m, opt = tiny_trainer(ctx())
lr0 = opt.param_groups[0]['lr']
for step in range(30):
    m.on_train_batch_end(None, None, step)
assert opt.param_groups[0]['lr'] == lr0, "default mode must not step per batch"
m.on_train_epoch_end()
assert opt.param_groups[0]['lr'] != lr0, "default mode must step at epoch end"
print("trainer, default mode: scheduler steps per epoch only (original behaviour)  OK")

# step mode without any step count must fail clearly, not silently use a wrong schedule
try:
    tiny_trainer(ctx(lr_schedule='step'))
    raise AssertionError("step mode accepted an unknown number of steps")
except RuntimeError as e:
    print(f"unknown step count rejected: {str(e)[:60]}...  OK")

print("\nALL LR-SCHEDULE CHECKS PASSED")
