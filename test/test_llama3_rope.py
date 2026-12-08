"""
[Thesis, added 2026-11-18] Checks the Llama-3 ("llama3") RoPE scaling in FlexLLaMA, on CPU:

  1. the rotation tables match Hugging Face's own implementation (plain and llama3),
  2. a tiny random Hugging Face Llama with llama3 RoPE scaling, loaded into FlexLLaMA,
     gives the same logits (so a real Llama-3 checkpoint will start as the real model),
  3. without the scaling the logits are clearly different (the test can tell),
  4. loading a scaled checkpoint into a model config WITHOUT scaling is refused.

Run from the repo root:   python -m test.test_llama3_rope
"""
import tempfile

import torch
from transformers import AutoModelForCausalLM, LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

import utils
from flex_modules.rope_attention import RoPEAttention
from networks.flexllama import FlexLLaMA, FlexLLaMAConfig


def hf_llama_config(scaling, theta=10000.0, **kw):
    base = dict(vocab_size=128, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, intermediate_size=128, max_position_embeddings=256,
                rms_norm_eps=1e-5, tie_word_embeddings=False, attention_bias=False)
    base.update(kw)
    params = {"rope_theta": theta, **(scaling or {"rope_type": "default"})}
    try:    # transformers 5.x
        return LlamaConfig(rope_parameters=params, **base)
    except TypeError:   # transformers 4.x
        return LlamaConfig(rope_theta=theta, rope_scaling=scaling, **base)


# ---- 1. rotation tables vs Hugging Face -------------------------------------------
for name, head_dim, hidden, heads, factor, theta, old_len in [
        ("Llama-3.2-1B style", 64, 2048, 32, 32.0, 500000.0, 8192),
        ("Llama-3.1-8B style", 128, 4096, 32, 8.0, 500000.0, 8192)]:
    scaling = dict(rope_type="llama3", factor=factor, low_freq_factor=1.0,
                   high_freq_factor=4.0, original_max_position_embeddings=old_len)
    for use_scaling in (True, False):
        cfg = hf_llama_config(scaling if use_scaling else None, theta=theta,
                              hidden_size=hidden, num_attention_heads=heads,
                              num_key_value_heads=heads, max_position_embeddings=131072)
        kind = "llama3" if use_scaling else "default"
        if use_scaling:
            inv_hf, _ = ROPE_INIT_FUNCTIONS[kind](cfg, "cpu")
        else:   # plain RoPE (transformers 5 has no 'default' entry in that table)
            inv_hf = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        attn = RoPEAttention((hidden,), (heads,), (heads,), rope_theta=theta, max_seq_len=64,
                             rope_scaling=scaling if use_scaling else None)
        pos = torch.arange(64).float()
        freqs = torch.outer(pos, inv_hf)
        want = torch.cat([freqs, freqs], dim=-1)
        assert torch.allclose(attn.cos_0, want.cos(), atol=1e-6), f"{name} {kind}: cos differs"
        assert torch.allclose(attn.sin_0, want.sin(), atol=1e-6), f"{name} {kind}: sin differs"
    print(f"{name}: cos/sin tables match Hugging Face (plain and llama3)")

# ---- 2/3/4. end to end with a tiny random model -------------------------------------
SCALING = dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
               original_max_position_embeddings=16)   # small, so scaling matters within 64 tokens
torch.manual_seed(0)
hf = AutoModelForCausalLM.from_config(hf_llama_config(SCALING)).eval()
ids = torch.randint(0, 128, (2, 64))
with torch.no_grad():
    want = hf(ids).logits


def make_flex(rope_scaling):
    return FlexLLaMA(FlexLLaMAConfig(
        vocab_size=128, max_seq_length=64, num_layers=2, hidden_dims=(64,), num_heads=(4,),
        num_kv_heads=(2,), intermediate_dims=(128,), rope_theta=10000.0, rms_norm_eps=1e-5,
        tie_embeddings=False, rope_scaling=rope_scaling)).eval()


with tempfile.TemporaryDirectory() as d:
    hf.save_pretrained(d)

    flex = make_flex(SCALING)
    utils.load_llama_weights_into_flexllama(flex, d)
    with torch.no_grad():
        got = flex(ids)
    err = (got - want).abs().max().item()
    assert err < 1e-4, f"scaled model differs from Hugging Face by {err}"
    print(f"tiny Llama with llama3 scaling: max logit difference to Hugging Face = {err:.2e}  OK")

    # 3. same weights, plain RoPE -> must be visibly different
    plain = make_flex(None)
    # copy the learned weights only; the cos/sin tables are buffers inside state_dict too
    weights = {k: v for k, v in flex.state_dict().items() if '.cos_' not in k and '.sin_' not in k}
    plain.load_state_dict(weights, strict=False)
    with torch.no_grad():
        err_plain = (plain(ids) - want).abs().max().item()
    assert err_plain > 1000 * err and err_plain > 1e-3, f"test cannot tell the difference ({err_plain})"
    print(f"same weights with plain RoPE: difference {err_plain:.2e} (test is sensitive)  OK")

    # 4. mismatch must be refused, not silently accepted
    try:
        utils.load_llama_weights_into_flexllama(make_flex(None), d)
        raise AssertionError("loading a llama3-scaled checkpoint into a plain-RoPE model was accepted")
    except ValueError as e:
        print(f"mismatch refused: {str(e)[:70]}...  OK")

# the preset for Llama-3.2-1B carries the scaling into the model config
from config.experiments import make_flexllama_warmstart_kd
tb = make_flexllama_warmstart_kd("llama3.2-1b", n_levels=5, min_frac=0.2)
assert tb.model_config.rope_scaling["factor"] == 32.0 and tb.model_config.rope_theta == 500000.0
print("preset llama3.2-1b -> FlexLLaMAConfig with rope_scaling factor 32, theta 500000  OK")

print("\nALL LLAMA-3 ROPE CHECKS PASSED")
