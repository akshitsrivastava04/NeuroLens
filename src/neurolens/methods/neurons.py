"""MLP neurons: direct logit attribution and max-activating examples.

A neuron is one coordinate of the `mlp_act` site, the input of the MLP's down-projection:
act(gate) * up in gated MLPs (Llama, Qwen, Gemma), the GELU output in GPT-2.
"""

import torch

from neurolens.methods.heads import _logit_dir
from neurolens.utils.progress import Progress

@torch.no_grad()
def neuron_dla(h, prompt, target, baseline=None, layers=None, pos=-1):
    """
    {layer: (n_neurons, )} direct logit attribution of each neuron at position pos. 

    neuron + the down-projection's bias sum exactly to the mlp_out's own attribution 
    """

    layers = list(range(h.n_layers)) if layers is None else list(layers)
    _, acts = h.run(prompt, taps=[(l, "mlp_act") for l in layers]  +  [(h.n_layers - 1, "resid_post")]) 
    d = _logit_dir(h, acts, target, baseline, pos)
    out = {}
    for l in layers:
        a = acts[(l, "mlp_act")][0, pos].float()
        W, bias = h.adapter.neuron_weights(h.model, l)
        W = W.float()
        raw = W @ a + (bias.float() if bias is not None else 0)
        scale = h.adapter.post_norm_scale(h.model, l, raw, part="mlp")
        out[l] = a * ((scale * d) @ W)
    return out 


def top_neurons(scores, k=10):
    """[(layer, neuron, score)] with the largest absolute score, largest first."""
    found = []
    for l, s in scores.items():
        idx = s.abs().topk(min(k, len(s))).indices.tolist()
        found += [(l, n, s[n].item()) for n in idx]
    return sorted(found, key=lambda f: abs(f[2]), reverse=True)[:k]


@torch.no_grad()
def max_activating(h, texts, neurons, k=10, largest=True, skip_first=1, progress=None, cancel=None):
    """{(layer, neuron): [{"text", "pos", "value"}, ...]} the k texts that move each neuron most.

    neurons: (layer, neuron) pairs. Each text counts once, at its strongest token; "text" is its index.
    largest=False finds the most negative values: a gated neuron's sign is arbitrary, so check both.
    skip_first: ignore the first tokens, whose activations are often outliers.
    """
    neurons = list(neurons)
    taps = [(l, "mlp_act") for l in sorted({l for l, _ in neurons})]
    sign = 1 if largest else -1
    found = {n: [] for n in neurons}
    p = Progress("max_activating", len(texts), progress, cancel)
    p.check()
    for i, text in enumerate(texts):
        _, acts = h.run(text, taps=taps)
        for l, n in neurons:
            a = acts[(l, "mlp_act")][0, skip_first:, n]
            if len(a):
                j = (sign * a).argmax().item()
                found[(l, n)].append({"text": i, "pos": j + skip_first, "value": a[j].item()})
        p.step()
    return {n: sorted(f, key=lambda e: sign * e["value"], reverse=True)[:k] for n, f in found.items()}

def mark_token(tok, text, pos, window=10):
    """The text around token `pos`, with that token in [[ ]], for printing an example."""
    ids = tok(text)["input_ids"]
    before, after = ids[max(0, pos - window):pos], ids[pos + 1:pos + 1 + window]
    return f"{tok.decode(before)}[[{tok.decode([ids[pos]])}]]{tok.decode(after)}"