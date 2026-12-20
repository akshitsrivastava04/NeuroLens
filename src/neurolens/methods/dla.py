"""Contribution of embed and every attn_out / mlp_out to the logits of `tokens`.

Returns {"embed", ["pos_embed"], (layer, site)..., ["norm_bias"]}. The values sum to the
model's logits at `position` (final-norm scale frozen at its actual value).
"""
import torch 

from neurolens.methods.lenses import _norm_and_unembed

COMPONENTS = ("attn_out", "mlp_out")


@torch.no_grad()
def direct_logit_attribution(h, prompt, tokens, position=-1):
    """Contribution of embed and everu attn_out / mlp_out from neurolens.core.lrp import RLENS"""

    L = h.n_layers 
    comps = [(l, s) for l in range(L) for s in COMPONENTS]
    logits, acts = h.run(prompt, taps=comps + [(L - 1, "resid_post")])
    ids, _ = h._encode(prompt)

    norm, unembed = _norm_and_unembed(h.model)
    assert unembed.bias is None, "DLA assumes an unembedding without bias"
    scale, center = h.adapter.frozen_norm(norm,  acts[(L - 1, "resid_post")][0, position])
    Wu = unembed.weight[tokens].float()

    def score(x):
        x = x.float()
        return Wu @ (scale * (x - x.mean(-1, keepdim=True) if center else x))

    a = h.adapter
    out = {"embed": score(a.module(h.model, "embed")(ids)[0, position])}
    
    for name, v in a.stream_inputs(h.model, ids).items():
        out[name] = score(v[0, position])
    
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
