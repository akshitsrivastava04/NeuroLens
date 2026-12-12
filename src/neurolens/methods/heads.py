"""Head-level readouts: attention patterns and per-head contributions to attn_out."""

from operator import attrgetter
import torch 

def _o_proj(h, layer): 
    a = h.adapter
    return attrgetter(f"{a.layers}.{layer}.{a.attn}.{a.attn_o}")(h.model)

@torch.no_grad()
def attention_pattern(h, prompt, layers=None):
    """{layer: (heads, T, T)} attention weights from tapped q, k (causal, default scale).

    Matches the fused kernel for full causal attention; sliding-window models differ only
    beyond their window length."""

    layers = list(range(h.n_layers)) if layers is None else list(layers)
    taps = [(l, s) for l in layers for s in ("attn_q", "attn_k")]
    _, acts = h.run(prompt, taps=taps)
    out = {}
    for l in layers: 
        q, k = acts[(l, "attn_q")][0].float(), acts[(l, "attn_k")][0].float()
        T, D = q.shape[1], q.shape[2]
        scores = q @ k.transpose(-1, -2) / D ** 0.5
        future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
        out[l] = scores.masked_fill(future, float("-inf")).softmax(-1)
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
        W = proj.weight.view(proj.weight.shape[0], H, D)      
        outs[l] = torch.einsum("htd,ehd->hte", z, W)
        biases[l] = proj.bias if proj.bias is not None else torch.zeros_like(W[:, 0, 0])
    return outs, biases