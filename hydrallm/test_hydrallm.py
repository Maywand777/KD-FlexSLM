"""
CPU tests for the HydraLLM recipe code (tiny models, no GPU, no downloads). Run from the
repo root:

    python -m hydrallm.test_hydrallm
"""
import math
import os
import tempfile
import types
from collections import Counter

import torch
import torch.nn.functional as F

import hydrallm.configs as hc
from hydrallm.trainer import HydraLLMKDTrainer, HydraLLMTrainingContext
from hydrallm import reorder
from networks.flexllama import FlexLLaMAConfig
from scripts.run_experiment import resolve_from_str
import utils

VOCAB, T = 128, 2.0


# ---------------------------------------------------------------- helpers
def tiny_config(n_levels=4):
    heads = tuple(range(1, n_levels + 1))
    return FlexLLaMAConfig(
        vocab_size=VOCAB, max_seq_length=32, num_layers=2,
        hidden_dims=tuple(16 * h for h in heads), num_heads=heads, num_kv_heads=heads,
        intermediate_dims=tuple(32 * h for h in heads), tie_embeddings=False)


def make_trainer(n_levels=4, **ctx_kwargs):
    ctx = HydraLLMTrainingContext(wandb_project_name=None, batch_size=2, max_seq_length=32,
                                  data_dir='/does/not/exist', **ctx_kwargs)
    torch.manual_seed(0)
    module = HydraLLMKDTrainer(tiny_config(n_levels), ctx)
    torch.manual_seed(123)
    teacher = torch.nn.Sequential(torch.nn.Embedding(VOCAB, 16), torch.nn.Linear(16, VOCAB))
    calls = []

    def teacher_fn(ids, _t=teacher):
        calls.append(1)
        return types.SimpleNamespace(logits=_t(ids))
    object.__setattr__(module, '_teacher', teacher_fn)
    logged, clipped = {}, []
    module.log = lambda name, val, **kw: logged.__setitem__(name, float(val.detach()))
    module.optimizers = lambda: types.SimpleNamespace(
        zero_grad=lambda: module.zero_grad(set_to_none=True), step=lambda: None)
    module.manual_backward = lambda loss, **kw: loss.backward(**kw)

    def clip(opt, gradient_clip_val, gradient_clip_algorithm):
        clipped.append((gradient_clip_val, gradient_clip_algorithm))
        torch.nn.utils.clip_grad_norm_(module.parameters(), gradient_clip_val)
    module.clip_gradients = clip
    module.train()
    return module, logged, clipped, teacher, calls


def grad_norm(module):
    return math.sqrt(sum(float(p.grad.pow(2).sum()) for p in module.parameters() if p.grad is not None))


def reference_losses(module, teacher, ids, level, kind):
    """Independent calculation from the definitions."""
    with torch.no_grad():
        module.submodel.set_level_use(level)
        s = module(ids)[:, :-1]
        t = teacher(ids)[:, :-1]
        V = s.shape[-1]
        ce = F.cross_entropy(s.reshape(-1, V), ids[:, 1:].reshape(-1))
        z = (torch.logsumexp(s, -1) ** 2).mean()
        log_s = F.log_softmax(s / T, -1).reshape(-1, V)
        log_t = F.log_softmax(t / T, -1).reshape(-1, V)
        if kind == 'forward':
            kl = F.kl_div(log_s, log_t, log_target=True, reduction='batchmean')
        else:
            kl = F.kl_div(log_t, log_s, log_target=True, reduction='batchmean')
    return float(ce), float(z), float(kl) * T ** 2


# ---------------------------------------------------------------- tests
def test_configs():
    b = resolve_from_str('flexllama,hydrallm.kd_tinyllama')
    mc, ctx = b.model_config, b.training_context
    assert tuple(mc.hidden_dims) == (192, 384, 576, 768), mc.hidden_dims
    assert tuple(mc.num_heads) == (3, 6, 9, 12) and tuple(mc.intermediate_dims) == (768, 1536, 2304, 3072)
    assert mc.max_seq_length == 2048 and mc.pretrained_hf_model == 'JackFram/llama-160m'
    assert b.training_method is HydraLLMKDTrainer
    # HydraLLM Table 9
    assert ctx.level_weights == (1, 1, 1, 3) and ctx.sampling_seed == 42
    assert ctx.kd_weight == 0.1 and ctx.kd_temperature == 2.0 and ctx.z_loss_alpha == 1e-5
    assert ctx.gradient_clip_val == 1.0 and ctx.learning_rate == 3e-4 and ctx.warmup_frac == 0.01
    assert ctx.lr_schedule == 'step' and ctx.epochs == 1 and ctx.kd_loss_type == 'forward'
    kw = ctx.loader_function.keywords
    assert kw['data_dir'] == hc.DATA_DIR and kw['batch_size'] == 6 and kw['max_seq_length'] == 2048
    assert hc.TOKENS_PER_STEP == 3072 * 16 == 49_152 and hc.TRAIN_TOKENS == 983_040_000
    assert 'tinyllama' in ctx.teacher_hf_model.lower()
    # variants
    assert resolve_from_str('flexllama,hydrallm.kd_tinyllama_reordered').model_config.pretrained_hf_model == hc.REORDERED_DIR
    assert resolve_from_str('flexllama,hydrallm.kd_tinyllama_reverse').training_context.kd_loss_type == 'reverse'
    assert resolve_from_str('flexllama,hydrallm.nokd').training_context.kd_weight == 0
    fixed = resolve_from_str('flexllama,hydrallm.fixed')
    assert tuple(fixed.model_config.hidden_dims) == (768,) and fixed.training_context.level_weights == (1,)
    # optimizer and schedule: AdamW wd 0.1, warmup 200 steps (1% of 20k), cosine to 0
    model = b.model_config.make_model()
    opt = ctx.make_optimizer(model)
    g = opt.param_groups[0]
    assert g['lr'] == 3e-4 and g['weight_decay'] == 0.1 and g['betas'] == (0.9, 0.999) and g['eps'] == 1e-8
    sch = ctx.make_scheduler(opt, total_steps=hc.STEPS)
    lrs = []
    for _ in range(hc.STEPS):
        lrs.append(opt.param_groups[0]['lr'])
        opt.step(); sch.step()
    assert lrs[0] < 3e-6 and abs(max(lrs) - 3e-4) < 1e-9 and lrs.index(max(lrs)) == 199 and lrs[-1] < 1e-8
    # the original configs are untouched
    assert 'fineweb_mm.kd_lambda05_lrfix' in resolve_from_str('flexllama', ) and 'hydrallm.kd_tinyllama' in resolve_from_str('flexllama')
    print('configs ok')


def test_sampling():
    m, *_ = make_trainer()
    step = [0]
    m._level_sampling_step = lambda: step[0]
    draws = []
    for step[0] in range(30_000):
        lv = m._select_levels('train')
        assert len(lv) == 1
        draws.append(lv[0])
    freq = Counter(draws)
    for lvl, expect in zip(range(4), (1 / 6, 1 / 6, 1 / 6, 1 / 2)):
        assert abs(freq[lvl] / len(draws) - expect) < 0.01, (lvl, freq)
    assert m._select_levels('val') == [0, 1, 2, 3] and m._select_levels('test') == [0, 1, 2, 3]
    # two GPUs (two trainer copies) agree at every step; a different seed gives a different draw
    m2, *_ = make_trainer()
    m2._level_sampling_step = lambda: step[0]
    for step[0] in range(500):
        assert m._select_levels('train') == m2._select_levels('train')
    m3, *_ = make_trainer(sampling_seed=7)
    m3._level_sampling_step = lambda: step[0]
    assert any(m._select_levels('train') != m3._select_levels('train') for step[0] in range(50))
    # bad weights are refused
    try:
        make_trainer(level_weights=(1, 1, 3))
    except ValueError:
        pass
    else:
        raise AssertionError('wrong number of weights accepted')
    print('sampling ok:', {k: round(v / len(draws), 3) for k, v in sorted(freq.items())})


def test_loss_and_clipping():
    ids = torch.randint(0, VOCAB, (2, 32))
    for kind in ('forward', 'reverse'):
        m, logged, clipped, teacher, calls = make_trainer(kd_loss_type=kind)
        m._select_levels = lambda stage: [2] if stage == 'train' else [0, 1, 2, 3]
        ce, z, kl = reference_losses(m, teacher, ids, 2, kind)
        m._step((ids, ids), 'train')
        assert abs(logged['train_level2_ce_loss'] - ce) < 1e-5
        assert abs(logged['train_level2_z_loss'] - z) < 1e-4
        assert abs(logged['train_level2_kl_loss'] - kl) < 1e-5, (kind, logged['train_level2_kl_loss'], kl)
        expect = ce + 1e-5 * z + 0.1 * kl           # CE + z-loss + 0.1 * KD, CE weight 1
        assert abs(logged['train_level2_loss'] - expect) < 1e-5
        assert len(calls) == 1                      # teacher forward once per batch
        assert clipped == [(1.0, 'norm')]
        assert grad_norm(m) <= 1.0 + 1e-4
        # validation covers every level
        m._step((ids, ids), 'val')
        assert all(f'val_level{i}_ppl' in logged for i in range(4))
    # clipping really limits the gradient when the limit is small
    m, _, clipped, *_ = make_trainer(gradient_clip_val=1e-3)
    m._step((ids, ids), 'train')
    assert clipped == [(1e-3, 'norm')] and grad_norm(m) <= 1e-3 + 1e-6
    # no teacher at all when kd_weight = 0: never called, loss = CE + z-loss
    m, logged, _, teacher, calls = make_trainer(kd_weight=0.0)
    m._select_levels = lambda stage: [1]
    ce, z, _ = reference_losses(m, teacher, ids, 1, 'forward')
    m._step((ids, ids), 'train')
    assert calls == [] and 'train_level1_kl_loss' not in logged
    assert abs(logged['train_level1_loss'] - (ce + 1e-5 * z)) < 1e-5
    assert m._load_teacher() is None
    print('loss, clipping, no-KD ok')


def test_micro_batching():
    """micro_batch_size cuts the batch into pieces; gradients and logged losses must equal the
    full-batch ones (needed for the 1-GPU run: 24 sequences as 4 pieces of 6)."""
    ids = torch.randint(0, VOCAB, (6, 32))
    results = []
    for micro in (None, 3, 2, 4):                   # 4 does not divide 6: last piece smaller
        m, logged, _, _, calls = make_trainer(micro_batch_size=micro, gradient_clip_val=1e9)
        m._select_levels = lambda stage: [2] if stage == 'train' else [0, 1, 2, 3]
        m._step((ids, ids), 'train')
        grads = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
        results.append((grads, dict(logged), len(calls)))
    ref_g, ref_log, ref_calls = results[0]
    assert ref_calls == 1
    for (g, lg, n), micro in zip(results[1:], (3, 2, 4)):
        assert torch.allclose(g, ref_g, atol=1e-6, rtol=1e-4), (micro, float((g - ref_g).abs().max()))
        for k in ('train_level2_loss', 'train_level2_ce_loss', 'train_level2_kl_loss', 'train_level2_z_loss'):
            assert abs(lg[k] - ref_log[k]) < 1e-5, (micro, k, lg[k], ref_log[k])
        assert n == -(-6 // micro)                  # one teacher pass per piece
    # validation also works in pieces
    m, logged, *_ = make_trainer(micro_batch_size=2)
    m._step((ids, ids), 'val')
    assert all(f'val_level{i}_ppl' in logged for i in range(4))
    print('micro-batching ok')


def test_head_init():
    m, *_ = make_trainer()
    layers = m.submodel.lm_head.layers
    assert not torch.equal(layers[0].weight, layers[3].weight[:, :16])    # random to start with
    assert m._init_level_heads_from_slice() == 3
    for i, lay in enumerate(layers[:-1]):
        assert torch.equal(lay.weight, layers[3].weight[:, :lay.weight.shape[1]]), i
    print('head init ok')


def tiny_hf_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
                      tie_word_embeddings=False, rms_norm_eps=1e-6)
    return LlamaForCausalLM(cfg).eval()


def descending(x):
    return bool(torch.all(x[..., :-1] >= x[..., 1:] * (1 - 1e-6)))


def test_reorder():
    hf = tiny_hf_llama()
    torch.manual_seed(1)
    batches = [torch.randint(0, VOCAB, (4, 16)) for _ in range(4)]
    probe = torch.randint(0, VOCAB, (2, 16))
    with torch.no_grad():
        before = hf(input_ids=probe).logits
    imp = reorder.collect_importance(hf, batches)
    assert imp['embedding'].shape == (32,) and imp['heads'].shape == (2, 4) and imp['ffn'].shape == (2, 64)
    assert bool((imp['heads'] > 0).all() and (imp['ffn'] > 0).all())
    perms = reorder.compute_permutations(imp)
    assert not torch.equal(perms['embedding'], torch.arange(32))            # something actually moves
    reorder.apply_permutations(hf, perms)
    with torch.no_grad():
        after = hf(input_ids=probe).logits
    assert float((before - after).abs().max()) < 1e-5, float((before - after).abs().max())
    # re-scoring the reordered model gives scores sorted most-important-first
    imp2 = reorder.collect_importance(hf, batches)
    assert descending(imp2['embedding']) and descending(imp2['heads']) and descending(imp2['ffn'])
    # and the reordered checkpoint loads into FlexLLaMA (the real warm-start path) unchanged
    with tempfile.TemporaryDirectory() as tmp:
        hf.save_pretrained(tmp)
        cfg = FlexLLaMAConfig(vocab_size=VOCAB, max_seq_length=64, num_layers=2, hidden_dims=(32,),
                              num_heads=(4,), num_kv_heads=(4,), intermediate_dims=(64,),
                              rms_norm_eps=1e-6, rope_theta=10000.0, tie_embeddings=False,
                              pretrained_hf_model=tmp)
        flex = cfg.make_model().eval()
        utils.load_llama_weights_into_flexllama(flex, tmp)
        with torch.no_grad():
            flex_logits = flex(probe)
    assert float((flex_logits - after).abs().max()) < 1e-4, float((flex_logits - after).abs().max())
    print('reorder ok (max logit change %.1e)' % float((before - after).abs().max()))


def test_reorder_hydra_style():
    """The authors'-way options: input-norm-only channel scores and text chunking."""
    hf = tiny_hf_llama()
    torch.manual_seed(1)
    batches = [torch.randint(0, VOCAB, (1, 16)) for _ in range(6)]
    probe = torch.randint(0, VOCAB, (2, 16))
    both = reorder.collect_importance(hf, batches, embed_norms='both')
    only = reorder.collect_importance(hf, batches, embed_norms='input')
    assert bool((both['embedding'] > only['embedding']).all())     # the second norm adds to the score
    assert torch.equal(both['heads'], only['heads']) and torch.equal(both['ffn'], only['ffn'])
    assert not torch.equal(reorder.compute_permutations(both)['embedding'],
                           reorder.compute_permutations(only)['embedding'])
    try:
        reorder.collect_importance(hf, batches, embed_norms='nope')
    except ValueError:
        pass
    else:
        raise AssertionError('bad embed_norms accepted')
    with torch.no_grad():
        before = hf(input_ids=probe).logits
    reorder.apply_permutations(hf, reorder.compute_permutations(only))
    with torch.no_grad():
        after = hf(input_ids=probe).logits
    assert float((before - after).abs().max()) < 1e-5
    # text chunking: tokenised once without special tokens, consecutive chunks of 2048, batch 1
    seen = {}

    def fake_tokenizer(text, return_tensors, add_special_tokens):
        seen['special'], seen['text'] = add_special_tokens, text
        return {'input_ids': torch.arange(5000)[None]}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'cal.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('To be, or not to be')
        chunks = reorder.load_calibration_text(path, fake_tokenizer, 2048)
    assert seen == {'special': False, 'text': 'To be, or not to be'}
    assert [tuple(c.shape) for c in chunks] == [(1, 2048), (1, 2048), (1, 904)]
    assert torch.equal(torch.cat(chunks, dim=1), torch.arange(5000)[None])
    # the new config points at the new folder and is otherwise the same as the first reordered one
    a = resolve_from_str('flexllama,hydrallm.kd_tinyllama_reordered')
    b = resolve_from_str('flexllama,hydrallm.kd_tinyllama_reordered_hydra')
    assert b.model_config.pretrained_hf_model == hc.REORDERED_HYDRA_DIR != hc.REORDERED_DIR
    assert tuple(a.model_config.hidden_dims) == tuple(b.model_config.hidden_dims)
    assert a.training_context.kd_weight == b.training_context.kd_weight == 0.1
    print('reorder (authors\' way) ok')


if __name__ == '__main__':
    test_configs()
    test_sampling()
    test_loss_and_clipping()
    test_micro_batching()
    test_head_init()
    test_reorder()
    test_reorder_hydra_style()
    print('ALL HYDRALLM TESTS PASSED')
