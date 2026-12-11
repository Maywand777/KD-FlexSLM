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


def test_gqa_dims_and_1b_configs():
    """1B student: levels cut whole kv groups; the 160M sizes are unchanged."""
    from config.experiments import TEACHER_PRESETS, _flex_llama_dims
    spec = TEACHER_PRESETS['llama3.2-1b']['dims_spec']
    hd, h, kv, im = hc._gqa_dims(**spec, n_levels=4, min_frac=0.25)
    assert hd == (512, 1024, 1536, 2048) and h == (8, 16, 24, 32), (hd, h)
    assert kv == (2, 4, 6, 8) and im == (2048, 4096, 6144, 8192), (kv, im)
    # every query head keeps the kv head it has in the full model (q head j -> kv head j // 4)
    g = spec['heads'] // spec['kv_heads']
    for H, KV in zip(h, kv):
        assert [j // (H // KV) for j in range(H)] == [j // g for j in range(H)]
    # MHA: identical to the generic helper (the 160M runs)
    spec160 = TEACHER_PRESETS['llama-160m']['dims_spec']
    assert hc._gqa_dims(**spec160, n_levels=4, min_frac=0.25) == tuple(
        tuple(x) for x in _flex_llama_dims(**spec160, n_levels=4, min_frac=0.25))
    # the configs
    main = resolve_from_str('flexllama,hydrallm1b.kd_llama8b_reordered_hydra')
    mc, ctx = main.model_config, main.training_context
    assert tuple(mc.hidden_dims) == hd and tuple(mc.num_kv_heads) == kv and mc.num_layers == 16
    assert mc.vocab_size == 128256 and mc.tie_embeddings and mc.rope_scaling['rope_type'] == 'llama3'
    assert mc.pretrained_hf_model == hc.REORDERED_HYDRA_DIR_1B and mc.max_seq_length == 2048
    assert ctx.teacher_hf_model == 'meta-llama/Llama-3.1-8B'
    assert ctx.kd_weight == 0.1 and ctx.level_weights == (1, 1, 1, 3) and ctx.micro_batch_size == 1
    kw = ctx.loader_function.keywords
    assert kw['data_dir'] == hc.DATA_DIR_1B != hc.DATA_DIR and kw['batch_size'] == 6
    assert kw['tokenizer_name'] == 'meta-llama/Llama-3.2-1B'
    assert resolve_from_str('flexllama,hydrallm1b.nokd_reordered_hydra').training_context.kd_weight == 0
    same = resolve_from_str('flexllama,hydrallm1b.kd_samesize_reordered_hydra').training_context
    assert same.teacher_hf_model == 'meta-llama/Llama-3.2-1B'
    fixed = resolve_from_str('flexllama,hydrallm1b.fixed')
    assert tuple(fixed.model_config.hidden_dims) == (2048,) and tuple(fixed.model_config.num_kv_heads) == (8,)
    assert fixed.model_config.pretrained_hf_model == 'meta-llama/Llama-3.2-1B'
    assert fixed.training_context.kd_weight == 0
    # 160M configs unchanged by the refactor
    old = resolve_from_str('flexllama,hydrallm.kd_tinyllama_reordered_hydra').model_config
    assert tuple(old.hidden_dims) == (192, 384, 576, 768) and old.rope_scaling is None
    # an 8B teacher with a 32k student is refused
    try:
        hc.make_hydrallm(teacher='llama3.1-8b')
    except ValueError:
        pass
    else:
        raise AssertionError('vocab mismatch accepted')
    print('1B configs ok')


def test_reorder_gqa():
    """GQA model (8 query heads, 2 kv heads, tied embeddings, like Llama-3.2-1B in small):
    reordering keeps the output, keeps kv groups together, and the reordered checkpoint warm-starts
    a 2-level FlexLLaMA whose SMALL level equals a plain Llama built from the sliced weights."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=VOCAB, num_hidden_layers=2, max_position_embeddings=64,
              tie_word_embeddings=True, rms_norm_eps=1e-5, head_dim=8)
    hf = LlamaForCausalLM(LlamaConfig(hidden_size=64, intermediate_size=128, num_attention_heads=8,
                                      num_key_value_heads=2, **kw)).eval()
    torch.manual_seed(1)
    batches = [torch.randint(0, VOCAB, (1, 16)) for _ in range(6)]
    probe = torch.randint(0, VOCAB, (2, 16))
    with torch.no_grad():
        before = hf(input_ids=probe).logits
    imp = reorder.collect_importance(hf, batches, embed_norms='input')
    perms = reorder.compute_permutations(imp, kv_heads=2)
    for q, k in zip(perms['heads'], perms['kv']):
        assert torch.equal(q.reshape(2, 4) // 4, k[:, None].expand(2, 4))      # groups stay whole
        assert sorted(q.tolist()) == list(range(8))
    # MHA path still accepted, a group-breaking order is refused
    bad = dict(perms, heads=[torch.tensor([0, 4, 1, 2, 3, 5, 6, 7])] * 2)
    try:
        reorder.apply_permutations(hf, bad)
    except ValueError:
        pass
    else:
        raise AssertionError('group-breaking head order accepted')
    reorder.apply_permutations(hf, perms)
    with torch.no_grad():
        after = hf(input_ids=probe).logits
    assert float((before - after).abs().max()) < 1e-5, float((before - after).abs().max())
    # groups (and heads inside them) are now sorted most-important-first
    imp2 = reorder.collect_importance(hf, batches, embed_norms='input')
    assert descending(imp2['heads'].reshape(2, 2, 4).sum(-1)) and descending(imp2['heads'].reshape(2, 2, 4))
    assert descending(imp2['ffn']) and descending(imp2['embedding'])

    hd, h, kv, im = hc._gqa_dims(64, 8, 2, 128, n_levels=2, min_frac=0.5)
    assert (hd, h, kv, im) == ((32, 64), (4, 8), (1, 2), (64, 128))
    with tempfile.TemporaryDirectory() as tmp:
        hf.save_pretrained(tmp)
        cfg = FlexLLaMAConfig(vocab_size=VOCAB, max_seq_length=64, num_layers=2, hidden_dims=hd,
                              num_heads=h, num_kv_heads=kv, intermediate_dims=im, rms_norm_eps=1e-5,
                              rope_theta=10000.0, tie_embeddings=True, pretrained_hf_model=tmp)
        flex = cfg.make_model().eval()
        utils.load_llama_weights_into_flexllama(flex, tmp)
    with torch.no_grad():
        flex.set_level_use(1)
        full = flex(probe)
        flex.set_level_use(0)
        small = flex(probe)
    assert float((full - after).abs().max()) < 1e-4, float((full - after).abs().max())
    # reference: a plain Llama with 4 query heads / 1 kv head made from the first 32 channels,
    # the first kv group (q heads 0-3 + kv head 0) and the first 64 MLP neurons
    torch.manual_seed(0)
    ref = LlamaForCausalLM(LlamaConfig(hidden_size=32, intermediate_size=64, num_attention_heads=4,
                                       num_key_value_heads=1, **kw)).eval()
    big = hf.state_dict()
    with torch.no_grad():
        for name, w in ref.state_dict().items():
            w.copy_(big[name][tuple(slice(0, n) for n in w.shape)])
        expect = ref(input_ids=probe).logits
    assert float((small - expect).abs().max()) < 1e-4, float((small - expect).abs().max())
    print('reorder GQA ok (max logit change %.1e)' % float((before - after).abs().max()))


def test_sandwich_5w():
    """5 widths, 3 per step: smallest + largest + one random middle level, identical on every GPU."""
    b = resolve_from_str('flexllama,hydrallm1b.kd_llama8b_reordered_hydra_5w_sandwich3')
    mc, ctx = b.model_config, b.training_context
    assert tuple(mc.hidden_dims) == (512, 768, 1280, 1536, 2048), mc.hidden_dims
    assert tuple(mc.num_heads) == (8, 12, 20, 24, 32) and tuple(mc.num_kv_heads) == (2, 3, 5, 6, 8)
    assert tuple(mc.intermediate_dims) == (1664, 3264, 4928, 6528, 8192), mc.intermediate_dims
    assert ctx.level_selection == 'sandwich' and ctx.levels_per_step == 3 and ctx.num_levels_per_step == 3
    assert ctx.kd_weight == 0.1 and ctx.teacher_hf_model == 'meta-llama/Llama-3.1-8B'
    assert resolve_from_str('flexllama,hydrallm1b.nokd_reordered_hydra_5w_sandwich3').training_context.kd_weight == 0
    # the existing configs keep one weighted level per step
    assert resolve_from_str('flexllama,hydrallm1b.kd_llama8b_reordered_hydra').training_context.level_selection == 'weighted'

    # selection on a tiny 5-level model; two trainers = two GPUs (different torch/python RNG state)
    def trainer(seed):
        ctx = HydraLLMTrainingContext(wandb_project_name=None, batch_size=2, max_seq_length=32,
                                      data_dir='/does/not/exist', level_weights=(1,) * 5,
                                      level_selection='sandwich', levels_per_step=3)
        torch.manual_seed(seed)
        import random as _r; _r.seed(seed)
        return HydraLLMKDTrainer(tiny_config(5), ctx)
    gpu0, gpu1 = trainer(0), trainer(99)
    middles = Counter()
    for step in range(3000):
        gpu0._level_sampling_step = gpu1._level_sampling_step = (lambda s=step: s)
        a, b_ = gpu0._select_levels('train'), gpu1._select_levels('train')
        assert a == b_, (step, a, b_)                                  # same on every GPU
        assert len(a) == 3 and a[0] == 0 and a[-1] == 4 and a[1] in (1, 2, 3), a
        middles[a[1]] += 1
    assert all(abs(middles[m] / 3000 - 1 / 3) < 0.04 for m in (1, 2, 3)), middles
    assert gpu0._select_levels('val') == [0, 1, 2, 3, 4]
    # one training step updates exactly the 3 chosen levels' losses and calls the teacher once per chunk
    m, logged, clipped, teacher, calls = make_trainer(n_levels=5, level_weights=(1,) * 5,
                                                     level_selection='sandwich', levels_per_step=3)
    m._level_sampling_step = lambda: 7
    chosen = m._select_levels('train')
    m._step((torch.randint(0, VOCAB, (2, 32)),) * 2, 'train')
    trained = sorted(int(k[len('train_level'):].split('_')[0]) for k in logged if k.endswith('_ce_loss'))
    assert trained == chosen and len(calls) == 1 and clipped == [(1.0, 'norm')], (trained, chosen, calls)
    # bad settings are refused
    for bad in (dict(level_selection='sandwich', levels_per_step=1),
                dict(level_selection='weighted', levels_per_step=3),
                dict(level_selection='nope')):
        try:
            HydraLLMTrainingContext(wandb_project_name=None, data_dir='/x', **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'accepted {bad}')
    print('5 widths, 3 per step ok: middle levels', dict(sorted(middles.items())))


def test_ta_term():
    """MatTA L_D: value, ramp, stop-gradient, and nothing else changes."""
    b = resolve_from_str('flexllama,hydrallm.kd_tinyllama_reordered_hydra_ta01')
    base = resolve_from_str('flexllama,hydrallm.kd_tinyllama_reordered_hydra')
    c, c0 = b.training_context, base.training_context
    assert (c.ta_weight, c.ta_temperature, c.ta_start_step, c.ta_ramp_steps, c.ta_level) == (0.1, 1.0, 2000, 2000, None)
    assert c0.ta_weight == 0 and resolve_from_str('flexllama,hydrallm.kd_tinyllama_reordered_hydra_ta05').training_context.ta_weight == 0.5
    for k in ('kd_weight', 'kd_temperature', 'level_weights', 'level_selection', 'learning_rate', 'z_loss_alpha'):
        assert getattr(c, k) == getattr(c0, k), k
    assert b.model_config.pretrained_hf_model == base.model_config.pretrained_hf_model

    ids = torch.randint(0, VOCAB, (2, 32))
    kw = dict(ta_weight=0.5, ta_start_step=10, ta_ramp_steps=4)
    m, logged, _, teacher, calls = make_trainer(**kw)
    # ramp: 0 before step 10, then 0.25, 0.5, 0.75, 1 (x 0.5)
    scales = []
    for st in (0, 9, 10, 11, 12, 13, 50):
        m._level_sampling_step = lambda st=st: st
        scales.append(m._ta_scale())
    assert scales == [0, 0, 0.125, 0.25, 0.375, 0.5, 0.5], scales

    # value on a narrow level (validation step = all levels, no optimizer)
    m._level_sampling_step = lambda: 100
    m._step((ids, ids), 'val')
    with torch.no_grad():
        m.submodel.set_level_use(3)
        log_ta = F.log_softmax(m(ids)[:, :-1], -1)
        for lvl in (0, 1, 2):
            m.submodel.set_level_use(lvl)
            log_s = F.log_softmax(m(ids)[:, :-1], -1)
            ref = float((log_ta.exp() * (log_ta - log_s)).sum(-1).mean())
            assert abs(logged[f'val_level{lvl}_ta_loss'] - ref) < 1e-5, (lvl, logged[f'val_level{lvl}_ta_loss'], ref)
            ce, z, kl = reference_losses(m, teacher, ids, lvl, 'forward')
            assert abs(logged[f'val_level{lvl}_loss'] - (ce + 1e-5 * z + 0.1 * kl + 0.5 * ref)) < 1e-4
    assert 'val_level3_ta_loss' not in logged        # the TA itself gets no TA term
    ce, z, kl = reference_losses(m, teacher, ids, 3, 'forward')
    assert abs(logged['val_level3_loss'] - (ce + 1e-5 * z + 0.1 * kl)) < 1e-4

    # stop-gradient: training level 0 with ONLY the TA term gives the TA-only weights (beyond
    # level 0's slice) no gradient; and before the ramp the step equals the no-TA trainer exactly
    def grads(trainer, step, level):
        trainer._level_sampling_step = lambda: step
        trainer._select_levels = lambda stage: [level]
        trainer._step((ids, ids), 'train')
        return {n: p.grad.clone() for n, p in trainer.named_parameters() if p.grad is not None}
    off, *_ = make_trainer()
    on, *_ = make_trainer(**kw)
    g_off, g_pre = grads(off, 5, 0), grads(on, 5, 0)
    assert g_off.keys() == g_pre.keys() and all(torch.equal(g_off[n], g_pre[n]) for n in g_off)
    g_on = grads(on, 100, 0)
    assert any(not torch.equal(g_off[n], g_on[n]) for n in g_off)   # the term does something
    # gradient of the TA term alone: zero outside level 0's slice (the TA's extra weights)
    only, *_ = make_trainer(kd_weight=0.0, z_loss_alpha=0.0, **kw)
    only._level_sampling_step = lambda: 100
    with torch.no_grad():
        only.submodel.set_level_use(3)
        log_ta = F.log_softmax(only(ids)[:, :-1], -1)
    only.submodel.set_level_use(0)
    log_s = F.log_softmax(only(ids)[:, :-1], -1)
    (log_ta.exp() * (log_ta - log_s)).sum(-1).mean().backward()
    top_head = only.submodel.lm_head.layers[3].weight
    assert top_head.grad is None or float(top_head.grad.abs().max()) == 0
    # 1B versions: the main 1B run plus the same TA settings
    for w, name in ((0.1, 'ta01'), (0.5, 'ta05')):
        t = resolve_from_str(f'flexllama,hydrallm1b.kd_llama8b_reordered_hydra_{name}')
        m0 = resolve_from_str('flexllama,hydrallm1b.kd_llama8b_reordered_hydra')
        assert (t.training_context.ta_weight, t.training_context.ta_start_step, t.training_context.ta_ramp_steps) == (w, 2000, 2000)
        assert tuple(t.model_config.hidden_dims) == tuple(m0.model_config.hidden_dims)
        assert t.training_context.teacher_hf_model == m0.training_context.teacher_hf_model
        assert t.model_config.pretrained_hf_model == m0.model_config.pretrained_hf_model
    print('MatTA TA term ok')


if __name__ == '__main__':
    test_configs()
    test_sampling()
    test_loss_and_clipping()
    test_micro_batching()
    test_head_init()
    test_reorder()
    test_reorder_hydra_style()
    test_gqa_dims_and_1b_configs()
    test_reorder_gqa()
    test_sandwich_5w()
    test_ta_term()
    print('ALL HYDRALLM TESTS PASSED')
