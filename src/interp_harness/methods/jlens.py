"""J-lens (Gurnee et al., 2026): decode layer l after transporting it with the mean Jacobian of the final residual stream w.r.t. layer l. """

import torch 
from interp_harness.methods.lenses import _norm_and_unembed

def jacobian_sums(h, prompt, layers, rows=None):
    """
    For one prompt and each layer l: 
        S_l[k, :] = sum_t, sum_{t` >= t} d h_final[t', k]/ d h_l[t, :]
    Returns ({layer: (n_rows, hidden)}, n_pairs). rows= None means all hidden coordinates.
    """

    final = (h.n_layers -1, "resid_post")
    sources = [(l, "resid_post") for l in layers]
    _, acts, deltas = h.forward_with_deltas(prompt, taps=[final], add_sites=sources)

    out = acts[final][0]
    T = out.shape[0]
    rows = list(range(h.hidden)) if rows is None else list(rows)
    S = {l: torch.zeros(len(rows), h.hidden, device=h.device) for l in layers}

    for r, k in enumerate(rows):
        grads = torch.autograd.grad(out[:, k].sum(), list(deltas.values()), retain_graph=True)
        for l, g in zip(layers, grads): 
            S[l][r] = g[0].sum(0)
    return S, T * (T + 1) // 2

def fit_jlens(h, prompts, layers, rows=None):
    """Mean only Jacobian per layer, averaged uniformly over all (t, t` >= t) pairs of all prompts"""

    total, pairs = None, 0
    for p in prompts: 
        S, n = jacobian_sums(h, p, layers, rows)
        total = S if total is None else {l: total[l] + S[l] for l in layers}
        pairs += n 
    return {l: total[l] / pairs for l in layers}

@torch.no_grad()
def jlens_decode(h, J, prompt, position=-1):
    """J-lens readout: unembed(norm(h_l @ J_l^T)) at one position,  for every layer in J."""
    taps = [(l, "resid_post") for l in J]
    _, acts = h.run(prompt, taps=taps)
    norm, unembed = _norm_and_unembed(h.model)
    return {l: unembed(norm(acts[(l, "resid_post")][:, position] @ J[l].T)) for l in J}

@torch.no_grad()
def jlens_vector(h, J_l, token_id): 
    """unit directon at layer l that the J lens associates with `token_id`"""
    _, unembed = _norm_and_unembed(h.model)
    v = J_l.T @ unembed.weight[token_id]
    return v / v.norm()