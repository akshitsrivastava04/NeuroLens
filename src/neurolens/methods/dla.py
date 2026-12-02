"""Contribution of embed and every attn_out / mlp_out to the logits of `tokens`.

Returns {"embed": (n_tok,), (layer, site): (n_tok,), ...}. The values sum to the
model's logits at `position` (final-norm scale frozen at its actual value).
"""
import torch 

from interp_harness.methods.lenses import _norm_and_unembed

COMPONENTS = ("attn_out", "mlp_out")

@torch.no_grad()
def direct_logit_attribution(h, prompt, tokens, position=-1):
    """Contribution of embed and everu attn_out / mlp_out from interp_harness.core.lrp import RLENS"""

    L = h.n_layers 
    comps = [(l, s) for l in range(L) for s in COMPONENTS]
    logits, acts = h.run(prompt, taps=comps + [(L - 1, "resid_post")])
    ids, _ = h._encode(prompt)

    norm, unembed = _norm_and_unembed(h.model)
    assert unembed.bias is None, "DLA assumes an unembedding without bias"
    resid = acts[(L-1, "resid_post")][0, position]
    scale = torch.rsqrt(resid.pow(2).mean() + norm.variance_epsilon)
    W = unembed.weight[tokens] * norm.weight

    def score(x):
        return (W @ x) * scale 

    out = {"embed": score(h.adapter.module(h.model, "embed")(ids)[0, position])}
    for k in comps:
        out[k] = score(acts[k][0, position])
    return out 

def logit_diff_attribution(contri, good=0, bad=1): 
    """Per component contribution to logit[good] - logit[bad] (indices into `tokens`)"""
    return {k: (v[good] - v[bad]).item() for k, v in contri.items()}

def top_components(attr, k=10):
    """The k-components with the largest absolute contribution, largest first """
    return sorted(attr.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
