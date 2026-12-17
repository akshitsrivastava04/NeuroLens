"""Head-level readouts: attention patterns and per-head contributions to attn_out."""

from operator import attrgetter
import torch 
from neurolens.methods.dla import frozen_norm_scale


def _o_proj(h, layer): 
    a = h.adapter
    return attrgetter(f"{a.layers}.{layer}.{a.attn}.{a.attn_o}")(h.model)

def _o_weight(h, proj, H, D):
    """o_proj weight as (hidden, H, D), whatever the storage layout."""
    W = proj.weight.t() if h.adapter.o_proj_transposed else proj.weight
    return W.reshape(W.shape[0], H, D)

def _post_norm_scale(h, layer, r):
    """Gemma post-norm with its rms frozen at the real attention output r: attn_out = scale * r."""
    a = h.adapter
    norm = attrgetter(f"{a.layers}.{layer}.{a.attn_post_norm}")(h.model)
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    r = r.float()
    return (norm.weight.float() + a.norm_offset) * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + eps)

def _logit_dir(h, prompt_acts, target, baseline, pos):
    a = h.adapter
    x = prompt_acts[(h.n_layers - 1, "resid_post")][0, pos]
    norm = attrgetter(a.final_norm)(h.model)
    scale, center = frozen_norm_scale(h, norm, x)
    W_U = attrgetter(a.unembed)(h.model).weight.float()
    s = scale * (W_U[target] - (W_U[baseline] if baseline is not None else 0))
    return s - s.mean() if center else s

def _attn_params(h, D):
    """Score scale and soft-cap as the model applies them."""
    cfg = h.model.config
    scale = getattr(cfg, "query_pre_attn_scalar", None) or D
    return scale ** -0.5, getattr(cfg, "attn_logit_softcapping", None)


def _pattern(q, k, scale=None, softcap=None):
    """Causal softmax over scores q kᵀ · scale, with optional soft-cap; q, k: (..., T, D)."""
    T, D = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-1, -2) * (D ** -0.5 if scale is None else scale)
    if softcap:
        scores = softcap * torch.tanh(scores / softcap)
    future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    return scores.masked_fill(future, float("-inf")).softmax(-1)

@torch.no_grad()
def attention_pattern(h, prompt, layers=None):
    """{layer: (heads, T, T)} attention weights from tapped q, k (causal; the model's own score scale and soft-cap).
    Matches the fused kernel for full causal attention; sliding-window models differ only
    beyond their window length."""

    layers = list(range(h.n_layers)) if layers is None else list(layers)
    taps = [(l, s) for l in layers for s in ("attn_q", "attn_k")]
    _, acts = h.run(prompt, taps=taps)
    out = {}
    for l in layers: 
        q, k = acts[(l, "attn_q")][0].float(), acts[(l, "attn_k")][0].float()
        scale, cap = _attn_params(h, q.shape[-1])
        out[l] = _pattern(q, k, scale, cap)
    return out 

@torch.no_grad()
def head_out(h, prompt, layers=None): 
    """{layer: (heads, T, hidden)} each head's contribution to attn_out, plus {layer: bias}.

    sum over heads + bias == attn_out exactly (o_proj is linear)."""

    layers = list(range(h.n_layers)) if layers is None else list(layers)
    _, acts = h.run(prompt, taps=[(l, "attn_z") for l in layers])
    outs, biases = {}, {}
    for l in layers:
        z = acts[(l, "attn_z")][0]                             
        proj = _o_proj(h, l)
        H, D = z.shape[0], z.shape[2]
        W = _o_weight(h, proj, H, D)    
        outs[l] = torch.einsum("htd,ehd->hte", z, W)
        biases[l] = proj.bias if proj.bias is not None else torch.zeros_like(W[:, 0, 0])

        if h.adapter.attn_post_norm: 
            s = _post_norm_scale(h, l, outs[l].sum(0) + biases[l])
            outs[l], biases[l] = outs[l] * s, biases[l] * s 
    return outs, biases

@torch.no_grad()
def head_dla(h, prompt, target, baseline=None, layers=None, pos=-1):
    """{layer: (heads,)} direct logit attribution of each head at position pos.

    Final-norm scale frozen at the real final residual, so heads + bias + MLPs + embed
    sum exactly to the logit (difference)."""

    layers = list(range(h.n_layers)) if layers is None else list(layers)
    taps = [(l, "attn_z") for l in layers] + [(h.n_layers - 1, "resid_post")]
    _, acts = h.run(prompt, taps=taps)
    d = _logit_dir(h, acts, target, baseline, pos)
    out = {}
    for l in layers:
        z = acts[(l, "attn_z")][0,:, pos].float()
        proj = _o_proj(h, l)
        H, D = z.shape 
        W = _o_weight(h, proj, H, D).float()
        per_head = torch.einsum("hd,ehd->he", z, W)           
        if h.adapter.attn_post_norm:
            b = proj.bias.float() if proj.bias is not None else 0
            per_head = per_head * _post_norm_scale(h, l, per_head.sum(0) + b)
        out[l] = per_head @ d
    return out

def head_atp(h, clean, corrupt, metric, layers=None):
    """{layer: (heads,)} attribution-patching estimate of patching each head clean -> corrupt.

    metric: logits -> scalar. First-order: (z_corrupt - z_clean) . d metric / d z at clean."""
    layers = list(range(h.n_layers)) if layers is None else list(layers)
    S = [(l, "attn_z") for l in layers]
    with torch.no_grad():
        _, corrupt_acts = h.run(corrupt, taps=S)
    _, clean_acts, grads = h.run_with_grad(clean, S, metric)
    if clean_acts[S[0]].shape != corrupt_acts[S[0]].shape: 
        raise ValueError("clean and corrupt prompts must have the same number of tokens")
    return {
        l: ((corrupt_acts[s] - clean_acts[s])[0].float() * grads[s][0].float()).sum((1, 2))
        for (l, _), s in zip(S, S)
    }

def head_atp_qk(h, clean, corrupt, metric, layers=None):
    """AtP* QK fix: {(layer, "q"|"k"): (heads,)} estimated effect of patching each head's
    queries or keys clean -> corrupt. Attention recomputed exactly; downstream linearised."""

    layers = list(range(h.n_layers)) if layers is None else list(layers)
    qk = [(l, s) for l in layers for s in ("attn_q", "attn_k")]
    with torch.no_grad():
        _, noise = h.run(corrupt, taps=qk)
        _, c = h.run(clean, taps=qk + [(l, "attn_v") for l in layers])
    _, _, grads = h.run_with_grad(clean, [(l, "attn_z") for l in layers], metric)
    if noise[qk[0]].shape != c[qk[0]].shape:
        raise ValueError("clean and corrupt prompts must have the same number of tokens")
    out = {}

    for l in layers:
        q, k, v = (c[(l, s)][0].float() for s in ("attn_q", "attn_k", "attn_v"))
        qn, kn = noise[(l, "attn_q")][0].float(), noise[(l, "attn_k")][0].float()
        gA = grads[(l, "attn_z")][0].float() @ v.transpose(-1, -2)
        scale, cap = _attn_params(h, q.shape[-1])
        A = _pattern(q, k, scale, cap)
        out[(l, "q")] = ((_pattern(qn, k, scale, cap) - A) * gA).sum((1, 2))
        out[(l, "k")] = ((_pattern(q, kn, scale, cap) - A) * gA).sum((1, 2))
    return out

def head_atp_graddrop(h, clean, corrupt, metric, layers=None, per_layer=False):
    """AtP* GradDrop: (1/(L-1)) Σ_ℓ |AtP with gradient through layer ℓ's outputs dropped|.

    per_layer=True returns {layer: (L, heads)} of the signed per-drop estimates."""

    layers = list(range(h.n_layers)) if layers is None else list(layers)
    L = h.n_layers
    S = [(l, "attn_z") for l in layers]
    outs = [(d, s) for d in range(L) for s in ("attn_out", "mlp_out")]
    with torch.no_grad():
        _, noise = h.run(corrupt, taps = S)
        _, c = h.run(clean, taps = S + outs)
    T = c[S[0]].shape[2]
    on = h._mask(T, None)
    off = torch.zeros_like(on)
    est = {l: [] for l in layers}
    for d in range(L):
        patches = {o: (c[o], on if o[0] == d else off) for o in outs}
        _, _, g = h.run_with_grad(clean, S, metric, patches=patches)
        for l, s in zip(layers, S):
            est[l].append(((noise[s] - c[s])[0].float() * g[s][0].float()).sum((1, 2)))
    est = {l: torch.stack(v) for l, v in est.items()}            # (L, heads)
    return est if per_layer else {l: v.abs().sum(0) / (L - 1) for l, v in est.items()}