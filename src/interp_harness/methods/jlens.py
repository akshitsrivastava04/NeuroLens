"""J-lens (Gurnee et al., 2026): decode layer l after transporting it with the mean Jacobian of the final residual stream w.r.t. layer l. """

import torch 
import time
from interp_harness.methods.lenses import _norm_and_unembed
from safetensors.torch import load_file, save_file

def _row_grads(out, inputs, chunk):
    """For each output coordinate k in `chunk`: d(sum_t' out[t', k])/ d input.

    out: (T, hidden). Returns one tensor per input, shaped (B, T, hidden),
    i.e. the gradient at every source position, not yet summed."""

    B = len(chunk)
    if B == 1: 
        grads = torch.autograd.grad(out[:, chunk[0]].sum(), inputs, retain_graph=True)
        return [g[0].unsqueeze(0) for g in grads]
    cot = torch.zeros(B, *out.shape, device=out.device, dtype=out.dtype)
    cot[torch.arange(B), :, torch.tensor(chunk)] = 1.0
    grads = torch.autograd.grad(
        out, inputs, grad_outputs=cot, retain_graph=True, is_grads_batched=True
    )
    return [g[:, 0] for g in grads]

def jacobian_sums(h, prompt, layers, rows=None, batch_rows=1):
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
    inputs = list(deltas.values())

    for start in range(0, len(rows), batch_rows):
        chunk = rows[start:start + batch_rows]
        grads = _row_grads(out, inputs, chunk)
        for l, g in zip(layers, grads):
            S[l][start:start + len(chunk)] = g.sum(1) 

    return S, T * (T + 1) // 2

def fit_jlens(h, prompts, layers, rows=None, batch_rows=1, verbose=False):
    """Mean Jacobian per layer, averaged uniformly over all (t, t` >= t) pairs of all prompts"""

    total, pairs, t0 = None, 0, time.time()
    for i, p in enumerate(prompts):
        S, n = jacobian_sums(h, p, layers, rows, batch_rows)
        total = S if total is None else {l: total[l] + S[l] for l in layers}
        pairs += n 
        if verbose: 
            print(f"[{i+1}/{len(prompts)}] {pairs} pairs, {time.time() - t0:.0f}s", flush=True)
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

def save_jlens(J, path, meta=None):
    """Save {layer: J matrix} as one safetensors file; meta values are stored as strings."""
    tensors = {f"L{l}": m.contiguous().cpu() for l, m in J.items()}
    save_file(tensors, str(path), metadata={k: str(v) for k, v in (meta or {}).items()})


def load_jlens(path, device="cpu"):
    """Load {layer: J matrix} saved by save_jlens."""
    return {int(k[1:]): v for k, v in load_file(str(path), device=str(device)).items()}