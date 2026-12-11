"""
Importance-based reordering of a pretrained Llama checkpoint  [Thesis, added 2026-11-26].

HydraLLM, Sec. 3.2.1 and Appendix B.2: before training, move the "important" units to the
FRONT of each sliced dimension, because slicing keeps the first k units and drops the rest.
The reordering does NOT change what the full model computes (checked below on real logits).

What is reordered (best recipe in the paper, "mag-cett-cett"):
  * hidden/embedding channels, ONE global order for the whole model, scored by
    ACTIVATION MAGNITUDE:  s_c = sum over layers, tokens of |x_c|,
    x = output of the pre-attention and pre-MLP RMSNorm (paper: "output of the pre-layer
    normalization"; both norms are used here). Applied to: embeddings, all RMSNorm weights,
    q/k/v/gate/up input columns, o/down output rows, final norm, (untied) lm_head columns.
  * attention heads, per layer, scored by CETT (normalised):
    s_h = mean over tokens of ||W_O,h u_h|| / ||y_attn||   (u_h = head output before o_proj).
    Applied to: q/k/v rows of that head and o_proj columns.
    GQA (kv heads < heads, e.g. Llama-3.2-1B: 32 query heads, 8 kv heads)  [added 2026-12-10]:
    a kv head and the g = heads/kv query heads that read it form a GROUP. Groups are ranked by
    the summed score of their query heads and moved as a whole (q rows, k/v rows, o_proj
    columns); inside a group the query heads are ranked by their own score. Prefix slicing
    with whole groups (q heads = multiple of g, see configs._gqa_dims) then keeps every query
    head with the kv head it was trained with. With MHA (g = 1) this is the same as before.
  * MLP neurons, per layer, scored by CETT (normalised):
    s_j = mean over tokens of |h_j| * ||W_down[:, j]|| / ||y_ffn||.
    Applied to: gate/up rows and down columns.

Usage (see hydrallm/reorder.sh):
  python -m hydrallm.reorder --model JackFram/llama-160m --calib-bin <val.bin> --out <folder>
The output folder is a normal Hugging Face checkpoint: point pretrained_hf_model at it.
Not implemented: the paper's other scorings (VxC).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F


# ---- 1. importance scores ------------------------------------------------------------------

@torch.no_grad()
def collect_importance(model, batches, device='cpu', embed_norms='both') -> dict:
    """Run the calibration batches ([B, T] LongTensors) through an HF Llama model and return
    {'embedding': [d], 'heads': [L, H], 'ffn': [L, I]} importance scores (higher = keep).

    embed_norms picks where the hidden-channel magnitude is measured:
      'both'  the outputs of the input norm AND the post-attention norm of every layer (default,
              what the first reordered run used);
      'input' only the output of each layer's input norm (what the authors' public code does,
              checked against github.com/tuhh-ncps/hydrallm sorting_llm/common.py on 2026-12-02)."""
    if embed_norms not in ('both', 'input'):
        raise ValueError(f"embed_norms must be 'both' or 'input', got {embed_norms!r}")
    cfg = model.config
    L, H, d, I = (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size,
                  cfg.intermediate_size)
    dh = getattr(cfg, 'head_dim', None) or d // H
    emb = torch.zeros(d, dtype=torch.float64)
    heads = torch.zeros(L, H, dtype=torch.float64)
    ffn = torch.zeros(L, I, dtype=torch.float64)
    seen = [0]
    hooks = []

    def norm_out(module, args, out):          # embedding magnitude, summed over layers
        emb.add_(out.abs().sum(dim=(0, 1)).double().cpu())

    def make_attn_pre(layer):                 # input of o_proj = concatenated head outputs
        def pre(module, args):
            u = args[0]                                        # [B, T, H*dh]
            W = module.weight                                  # [d, H*dh]
            y_norm = F.linear(u, W).norm(dim=-1).clamp_min(1e-8)   # [B, T]
            uh = u.reshape(*u.shape[:2], H, dh)
            for h in range(H):
                c = F.linear(uh[:, :, h], W[:, h * dh:(h + 1) * dh]).norm(dim=-1)
                heads[layer, h] += (c / y_norm).sum().double().cpu()
        return pre

    def make_ffn_pre(layer):                  # input of down_proj = silu(gate) * up
        def pre(module, args):
            h = args[0]                                        # [B, T, I]
            W = module.weight                                  # [d, I]
            y_norm = F.linear(h, W).norm(dim=-1).clamp_min(1e-8)   # [B, T]
            c = h.abs() * W.norm(dim=0)                        # |h_j| * ||W_down[:, j]||
            ffn[layer] += (c / y_norm.unsqueeze(-1)).sum(dim=(0, 1)).double().cpu()
        return pre

    for i, block in enumerate(model.model.layers):
        hooks.append(block.input_layernorm.register_forward_hook(norm_out))
        if embed_norms == 'both':
            hooks.append(block.post_attention_layernorm.register_forward_hook(norm_out))
        hooks.append(block.self_attn.o_proj.register_forward_pre_hook(make_attn_pre(i)))
        hooks.append(block.mlp.down_proj.register_forward_pre_hook(make_ffn_pre(i)))

    model.eval()
    try:
        for ids in batches:
            ids = ids.to(device)
            model(input_ids=ids)
            seen[0] += ids.shape[0] * ids.shape[1]
    finally:
        for hk in hooks:
            hk.remove()
    return {'embedding': emb, 'heads': heads / seen[0], 'ffn': ffn / seen[0]}


def compute_permutations(imp: dict, kv_heads: int = None) -> dict:
    """Most important first. Stable sort, so ties keep their original order.

    kv_heads (GQA): the head order is built per group: groups of g = H / kv_heads consecutive
    query heads (they share kv head h // g) are ranked by their summed score, and the query heads
    inside each group by their own score. 'kv' then holds the matching kv-head order.
    kv_heads = None or H: plain per-head order (MHA), 'kv' = the same order."""
    def order(scores):
        return torch.argsort(scores, descending=True, stable=True)

    def head_perm(scores):
        H = scores.shape[0]
        kv = H if kv_heads is None else int(kv_heads)
        if H % kv:
            raise ValueError(f"{H} heads cannot be split into {kv} kv groups")
        g = H // kv
        grouped = scores.reshape(kv, g)
        group_order = order(grouped.sum(dim=1))                     # [kv]
        q = torch.cat([grp * g + order(grouped[grp]) for grp in group_order.tolist()])
        return q, group_order

    hp = [head_perm(r) for r in imp['heads']]
    return {'embedding': order(imp['embedding']),
            'heads': [q for q, _ in hp],
            'kv': [k for _, k in hp],
            'ffn': [order(r) for r in imp['ffn']]}


# ---- 2. apply the permutations (function-preserving) -----------------------------------------

@torch.no_grad()
def apply_permutations(model, perms: dict) -> None:
    """Permute the weights of an HF Llama model in place according to `perms`."""
    cfg = model.config
    H = cfg.num_attention_heads
    KV = getattr(cfg, 'num_key_value_heads', None) or H
    g = H // KV
    dh = getattr(cfg, 'head_dim', None) or cfg.hidden_size // H
    e = perms['embedding']
    # GQA: a kv head and its g query heads must move together. Checked for every layer BEFORE
    # anything is changed, so a refused order leaves the model as it was.
    kv_perms = perms.get('kv') if KV != H else perms['heads']
    if KV != H:
        if kv_perms is None:
            raise ValueError("GQA model: perms need a 'kv' order; use compute_permutations(..., kv_heads=...)")
        for hp, kp in zip(perms['heads'], kv_perms):
            if not torch.equal(hp.reshape(KV, g) // g, kp[:, None].expand(KV, g)):
                raise ValueError("head order does not keep kv groups together; "
                                 "use compute_permutations(..., kv_heads=...)")

    def cols(lin, idx):
        lin.weight.copy_(lin.weight[:, idx])

    def rows(lin, idx):
        lin.weight.copy_(lin.weight[idx, :])

    model.model.embed_tokens.weight.copy_(model.model.embed_tokens.weight[:, e])
    if not cfg.tie_word_embeddings:                       # tied: already permuted with the embedding
        cols(model.lm_head, e)
    model.model.norm.weight.copy_(model.model.norm.weight[e])

    for i, block in enumerate(model.model.layers):
        block.input_layernorm.weight.copy_(block.input_layernorm.weight[e])
        block.post_attention_layernorm.weight.copy_(block.post_attention_layernorm.weight[e])
        attn, mlp = block.self_attn, block.mlp

        for lin in (attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj):
            cols(lin, e)                                  # read the hidden channels
        rows(attn.o_proj, e)                              # write the hidden channels
        rows(mlp.down_proj, e)

        hp, kp = perms['heads'][i], kv_perms[i]           # head h -> its dh rows/columns
        idx = (hp[:, None] * dh + torch.arange(dh)).reshape(-1)
        kidx = (kp[:, None] * dh + torch.arange(dh)).reshape(-1)
        rows(attn.q_proj, idx)
        for lin in (attn.k_proj, attn.v_proj):
            rows(lin, kidx)
        cols(attn.o_proj, idx)

        fp = perms['ffn'][i]
        rows(mlp.gate_proj, fp)
        rows(mlp.up_proj, fp)
        cols(mlp.down_proj, fp)


# ---- 3. command line ---------------------------------------------------------------------

def load_calibration(bin_path: str, dtype: str, windows: int, seq_len: int, seed: int) -> list:
    data = np.memmap(bin_path, dtype=np.dtype(dtype), mode='r')
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(data) - seq_len - 1, size=windows)
    return [torch.from_numpy(data[s:s + seq_len].astype(np.int64))[None] for s in starts]


def load_calibration_text(text_path: str, tokenizer, chunk_len: int = 2048) -> list:
    """The authors' way (sorting_llm/core.py + common.py in their repo): read the whole text file,
    tokenise it once WITHOUT special tokens, cut it into consecutive non-overlapping chunks of
    chunk_len tokens (the last one may be shorter) and feed them one at a time (batch size 1)."""
    with open(text_path, encoding='utf-8') as f:
        text = f.read()
    ids = tokenizer(text, return_tensors='pt', add_special_tokens=False)['input_ids']   # [1, N]
    return [ids[:, i:i + chunk_len] for i in range(0, ids.shape[1], chunk_len)]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='JackFram/llama-160m')
    p.add_argument('--calib-bin', default=None, help='token file, e.g. .../fineweb_bin/.../val.bin '
                                                     '(use this OR --calib-text)')
    p.add_argument('--calib-text', default=None, help="plain text file, used the authors' way: tokenised "
                                                      'once, cut into --chunk-len chunks, batch size 1')
    p.add_argument('--chunk-len', type=int, default=2048, help='chunk length for --calib-text')
    p.add_argument('--embed-norms', default='both', choices=['both', 'input'],
                   help="where the hidden-channel magnitude is measured; 'input' = the authors' code")
    p.add_argument('--dtype', default=None, help='token dtype; default: read meta.json next to the bin')
    p.add_argument('--out', required=True, help='folder for the reordered checkpoint')
    p.add_argument('--windows', type=int, default=128)
    p.add_argument('--seq-len', type=int, default=1024)
    p.add_argument('--batch', type=int, default=8, help='windows per forward pass')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--tol', type=float, default=1e-3,
                   help='largest allowed |logit| change from the reordering (fp32 rounding only; a 1B '
                        'model sums over more channels, so its rounding noise is larger)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    if (args.calib_bin is None) == (args.calib_text is None):
        p.error('give exactly one of --calib-bin and --calib-text')
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device)
    if args.calib_text is not None:
        tok = AutoTokenizer.from_pretrained(args.model)
        batches = load_calibration_text(args.calib_text, tok, args.chunk_len)
        windows = batches
        calib_desc = {'calib_text': args.calib_text, 'chunk_len': args.chunk_len, 'chunks': len(batches),
                      'tokens': int(sum(b.shape[1] for b in batches))}
    else:
        dtype = args.dtype
        if dtype is None:
            with open(os.path.join(os.path.dirname(args.calib_bin), 'meta.json')) as f:
                dtype = json.load(f)['dtype']
        windows = load_calibration(args.calib_bin, dtype, args.windows, args.seq_len, args.seed)
        batches = [torch.cat(windows[i:i + args.batch]) for i in range(0, len(windows), args.batch)]
        calib_desc = {'calib_bin': args.calib_bin, 'windows': args.windows, 'seq_len': args.seq_len}

    check = batches[0][:2, :512].to(args.device)
    with torch.no_grad():
        before = model(input_ids=check).logits.cpu()

    print(f"scoring {len(windows)} calibration pieces ({calib_desc}), embed_norms={args.embed_norms} ...",
          flush=True)
    imp = collect_importance(model, batches, device=args.device, embed_norms=args.embed_norms)
    kv_heads = getattr(model.config, 'num_key_value_heads', None)
    perms = compute_permutations({k: v for k, v in imp.items()}, kv_heads=kv_heads)
    model.cpu()
    apply_permutations(model, perms)
    model.to(args.device)
    with torch.no_grad():
        after = model(input_ids=check).logits.cpu()
    diff = float((before - after).abs().max())
    print(f"max |logit difference| before vs after reordering: {diff:.3e}", flush=True)
    if diff > args.tol:
        raise RuntimeError(f"reordering changed the model output (max diff {diff:.3e}); not saving")

    os.makedirs(args.out, exist_ok=True)
    model.cpu().save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    with open(os.path.join(args.out, 'reorder_meta.json'), 'w') as f:
        json.dump({'source_model': args.model, 'recipe': 'mag-cett-cett (HydraLLM, B.2)',
                   'embed_norms': args.embed_norms, **calib_desc, 'max_logit_diff': diff}, f, indent=2)
    print(f"saved reordered checkpoint to {args.out}")


if __name__ == '__main__':
    main()
