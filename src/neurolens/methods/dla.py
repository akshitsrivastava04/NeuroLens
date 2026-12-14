"""Contribution of embed and every attn_out / mlp_out to the logits of `tokens`.

Returns {"embed", ["pos_embed"], (layer, site)..., ["norm_bias"]}. The values sum to the
model's logits at `position` (final-norm scale frozen at its actual value).
"""
import torch 

from neurolens.methods.lenses import _norm_and_unembed

COMPONENTS = ("attn_out", "mlp_out")

def frozen_norm_scale(h, norm, resid):
    """Finlal norm with its statistics frozen at `resid` : c -> scale * P(c), where P centres c if `center` (LayerNorm) and is the identity otherwise (RMSNorm). Returns (scale, center)."""
    a, x = h.adapter, resid.float()
    w = norm.weight.float() + a.norm_offset
    if a.norm == "layernorm":
        return w * torch.rsqrt(x.var(-1, unbiased=False) + norm.eps), True
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    return w * torch.rsqrt(x.pow(2).mean(-1) + eps), False

@torch.no_grad()
def direct_logit_attribution(h, prompt, tokens, position=-1):
    """Contribution of embed and everu attn_out / mlp_out from neurolens.core.lrp import RLENS"""

    L = h.n_layers 
    comps = [(l, s) for l in range(L) for s in COMPONENTS]
    logits, acts = h.run(prompt, taps=comps + [(L - 1, "resid_post")])
    ids, _ = h._encode(prompt)

    norm, unembed = _norm_and_unembed(h.model)
    assert unembed.bias is None, "DLA assumes an unembedding without bias"
    scale, center = frozen_norm_scale(h, norm, acts[(L - 1, "resid_post")][0, position])
    Wu = unembed.weight[tokens].float()

    def score(x):
        x = x.float()
        return Wu @ (scale * (x - x.mean(-1, keepdim=True) if center else x))

    a = h.adapter
    out = {"embed": score(a.module(h.model, "embed")(ids)[0, position])}
    
    if a.pos_embed:
        pos = torch.arange(ids.shape[1], device=ids.device)
        out["pos_embed"] = score(a.module(h.model, "pos_embed")(pos)[position])

    for k in comps:
        out[k] = score(acts[k][0, position])

    if getattr(norm, "bias", None) is not None:
        out["norm_bias"] = Wu @ norm.bias.float()
    return out

def logit_diff_attribution(contri, good=0, bad=1): 
    """Per component contribution to logit[good] - logit[bad] (indices into `tokens`)"""
    return {k: (v[good] - v[bad]).item() for k, v in contri.items()}

def top_components(attr, k=10):
    """The k-components with the largest absolute contribution, largest first """
    return sorted(attr.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
