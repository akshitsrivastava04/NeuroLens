"""Edge attribution patching (Syed et al., 2023) over residual-stream edges.

Senders write to the stream (embed, attn_out, mlp_out); receivers read it through
their norm (attn_in, mlp_in, readout_in). score(u -> v) = (a_u^corrupt - a_u^clean)
. dm/d(input of v via v only), from one forward and one backward pass.
"""

import torch 

def senders(n_layers):
    return [(0, "embed")] + [(l, s) for l in range(n_layers) for s in ("attn_out", "mlp_out")]

def receivers(n_layers):
    return [(l, r) for l in range(n_layers) for r in ("attn_in", "mlp_in")] + [(n_layers, "readout_in")]

def _order(site):
    """Position in the forward pass; sender u feeds receiver v iff _order(u) < _order(v)."""
    l, name = site
    return {"embed": -1, "attn_out": 2 * l, "attn_in": 2 * l, "mlp_out": 2 * l + 1,
            "mlp_in": 2 * l + 1, "readout_in": 2 * l}[name]

def edge_attribution_patching(h, clean, corrupt, metric):
    """Returns (scores (S, R) with NaN for non-causal pairs, sender list, receiver list)."""
    S, R = senders(h.n_layers), receivers(h.n_layers)
    _, clean_acts = h.run(clean, taps=S)
    _, corrupt_acts = h.run(corrupt, taps=S)
    if clean_acts[S[0]].shape != corrupt_acts[S[0]].shape:
        raise ValueError("clean and corrupt prompts must have the same number of tokens")
    _, _, grads = h.run_with_grad(clean, R, metric)

    dA = torch.stack([(corrupt_acts[s] - clean_acts[s])[0] for s in S])    
    G = torch.stack([grads[r][0] for r in R])                               
    scores = torch.einsum("sth,rth->sr", dA.float(), G.float())
    causal = torch.tensor([[_order(s) < _order(r) for r in R] for s in S], device=scores.device)
    return scores.masked_fill(~causal, float("nan")), S, R

@torch.no_grad()
def exact_edge_patching(h, clean, corrupt, metric, edges):
    """{(u, v): metric change when only edge u -> v carries u's corrupt activation}."""
    us = sorted({u for u, _ in edges})
    _, clean_acts = h.run(clean, taps=us)
    _, corrupt_acts = h.run(corrupt, taps=us)
    base = float(metric(h.run(clean)[0]))
    out = {}
    for u, v in edges:
        delta = corrupt_acts[u] - clean_acts[u]
        logits, _ = h.run(clean, adds={v: (delta[0], None)})
        out[(u, v)] = float(metric(logits)) - base
    return out