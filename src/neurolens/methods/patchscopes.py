"""Patchscopes (Ghandeharioun et al., 2024): the model describes its own hidden states.

A hidden state from the source prompt replaces one token's state inside a target prompt, and
the model writes on from there. The target prompt decides what is asked about the state.
"""

import torch 
from neurolens.utils.progress import Progress

IDENTITY = "cat -> cat; 1135 -> 1135; hello -> hello; x"
DESCRIBE = ("Paris: the capital city of France, Albert Einstein: a physicist known for relativity, "
            "Toyota: a Japanese car maker, x")

@torch.no_grad()
def patchscope(h, source, target=DESCRIBE, layers=None, source_pos=-1, target_pos=-1, target_layer=None,
               max_new_tokens=10, source_h=None, transform=None, progress=None, cancel=None):
    """{source layer: {"text", "ids", "logits"}}: the greedy continuation of `target`, per source layer.

    Reads resid_post at source_pos and writes it at target_pos, in target_layer (default: the layer
    it came from). "logits" is the first new token's row, shape (1, vocab).
    source_h: Harness of another model to read from. transform: applied to each hidden state, e.g. to
        map between models of different hidden size.
    """

    src = source_h or h 
    layers = list(range(src.n_layers)) if layers is None else list(layers)
    _, acts = src.run(source, taps=[(l, "resid_post") for l in layers])
    states = {l: acts[(l, "resid_post")][:, [source_pos]].to(h.device) for l in layers}
    if transform is not None:
        states = {l: transform(v) for l,v in states.items()}

    prompt = h._encode(target)[0][0]
    pos = target_pos % len(prompt)
    into = {l: l if target_layer is None else target_layer % h.n_layers for l in layers}
    off = {(t, "resid_post"): (torch.zeros_like(states[layers[0]]), []) for t in sorted(set(into.values()))}
    eos = h.model.generation_config.eos_token_id
    stop = set(eos) if isinstance(eos, (list, tuple)) else {eos}

    p = Progress("patchscopes", len(layers), progress, cancel)
    p.check()
    out = {}
    for l in layers: 
        patches = {**off, (into[l], "resid_post"): (states[l], [pos])}   
        ids, new, first = prompt, [], None
        while len(new) < max_new_tokens:
            row = h.run(ids, patches=patches)[0][:, -1]
            first = row if first is None else first
            token = row.argmax(-1)
            if token.item() in stop:
                break
            new.append(token.item())
            ids = torch.cat([ids, token])
        out[l] = {"text": h.tok.decode(new), "ids": new, "logits": first}
        p.step(layer=l)
    return out