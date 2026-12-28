"""implementation of lenses"""

import torch 
from neurolens.adapters.base import get_adapter

def _norm_and_unembed(model):
    """Final norm + unembedding, located by the model family's adapter."""
    a = get_adapter(model)
    return a.module(model, "final_norm"), a.module(model, "unembed")

def readout(model, x):
    """The model's own decoding of a residual: final norm, unembedding, final-logit soft-cap."""
    norm, unembed = _norm_and_unembed(model)
    lg = unembed(norm(x.to(unembed.weight.dtype)))
    cap = getattr(model.config, "final_logit_softcapping", None)
    return cap * torch.tanh(lg / cap) if cap else lg


@torch.no_grad()
def logit_lens(harness, prompt, layers=None, position=-1):
    """Decode resid_post at each layer through the model's own final norm + unembedding."""

    layers = list(range(harness.n_layers)) if layers is None else list(layers)
    taps = [(i, "resid_post") for i in layers]
    final_logits, acts = harness.run(prompt, taps=taps)

    norm, unembed = _norm_and_unembed(harness.model)
    cap = getattr(harness.model.config, "final_logit_softcapping", None)

    def read(x):
        lg = unembed(norm(x))
        return cap * torch.tanh(lg / cap) if cap else lg

    per_layer = {i: read(acts[(i, "resid_post")][:, position]) for i in layers}
    return final_logits, per_layer

def top_tokens(tokenizer, logits, k=3, filter_readout=False):
    """[(token_string, probability), ...] for the top-k entries of one logits row"""
    probs = logits.softmax(-1)[0]
    if not filter_readout: 
        p, idx = probs.topk(k)
        return [(tokenizer.decode(int(i)), float(pp)) for pp, i in zip(p, idx)]
    out = []
    for i in probs.argsort(descending=True).tolist():
        s = tokenizer.decode(i)
        if any(ch.isalnum() for ch in s):   # Unicode-aware: Devanagari, Chinese, etc. count
            out.append((s, float(probs[i])))
            if len(out) == k:
                break
    return out