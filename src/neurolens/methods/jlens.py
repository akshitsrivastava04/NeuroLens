"""J-lens (Gurnee et al., 2026): decode layer l after transporting it with the mean Jacobian of the final residual stream w.r.t. layer l. """

import torch 
from neurolens.utils.progress import Progress, print_progress
import time
from neurolens.methods.lenses import _norm_and_unembed, readout
from safetensors.torch import load_file, save_file

def _row_grads(out, inputs, chunk, target=None):
    """For each k in `chunk`: d(sum over target t' of out[t', k]) / d input.

    target: optional (T,) bool mask of t' to include (default: all positions).
    Returns one (B, T, hidden) tensor per input.
    """
    B = len(chunk)
    w = (torch.ones(out.shape[0], device=out.device, dtype=out.dtype) if target is None
         else target.to(out.device, out.dtype))
    if B == 1:
        grads = torch.autograd.grad((out[:, chunk[0]] * w).sum(), inputs, retain_graph=True)
        return [g[0].unsqueeze(0) for g in grads]
    cot = torch.zeros(B, *out.shape, device=out.device, dtype=out.dtype)
    cot[torch.arange(B), :, torch.tensor(chunk)] = w       
    grads = torch.autograd.grad(
        out, inputs, grad_outputs=cot, retain_graph=True, is_grads_batched=True
    )
    return [g[:, 0] for g in grads]

def kept_positions(T, skip_first):
    """Positions used by J++-style fits: drop the first `skip_first` (attention sinks)
    and the final position, as in jpp_lens."""
    if T - 1 <= skip_first:
        raise ValueError(f"prompt too short: {T} tokens, need > {skip_first + 1}")
    return torch.arange(skip_first, T - 1)

def jacobian_sums(h, prompt, layers, rows=None, batch_rows=1, skip_first=None, lrp=None):
    """
    For one prompt and each layer l: 
        S_l[k, :] = sum_t, sum_{t` >= t} d h_final[t', k]/ d h_l[t, :]
    Returns ({layer: (n_rows, hidden)}, n_pairs). rows= None means all hidden coordinates.
    """

    final = (h.n_layers -1, "resid_post")
    sources = [(l, "resid_post") for l in layers]
    _, acts, deltas = h.forward_with_deltas(prompt, taps=[final], add_sites=sources, lrp=lrp)

    out = acts[final][0]
    T = out.shape[0]
    target, src = None, slice(None)

    if skip_first is not None:
        keep = kept_positions(T, skip_first).to(out.device)
        target = torch.zeros(T, dtype=torch.bool, device=out.device)
        target[keep] = True
        src = keep

    rows = list(range(h.hidden)) if rows is None else list(rows)
    S = {l: torch.zeros(len(rows), h.hidden, device=h.device) for l in layers}
    inputs = list(deltas.values())

    for start in range(0, len(rows), batch_rows):
        chunk = rows[start:start + batch_rows]
        for l, g in zip(layers, _row_grads(out, inputs, chunk, target)):
            S[l][start:start + len(chunk)] = g[:, src].float().sum(1)   # sum over (kept) sources
    n = T * (T + 1) // 2 if skip_first is None else len(keep)
    return S, n

def fit_jlens(h, prompts, layers, rows=None, batch_rows=1, skip_first=None, verbose=False, lrp=None, progress=None, cancel=None):
    """Mean Jacobian per layer, averaged uniformly over all (t, t` >= t) pairs of all prompts"""
    
    if verbose and progress is None:
        progress = print_progress
    pg = Progress("fit_jlens", len(prompts), progress, cancel)
    pg.check()
    total, count = None, 0
    for i, p in enumerate(prompts):
        S, n = jacobian_sums(h, p, layers, rows, batch_rows, skip_first, lrp=lrp)
        total = S if total is None else {l: total[l] + S[l] for l in layers}
        count += n
        pg.step(units=count)
    return {l: total[l] / count for l in layers}

@torch.no_grad()
def jlens_decode(h, J, prompt, position=-1):
    """J-lens readout: unembed(norm(h_l @ J_l^T)) at one position,  for every layer in J."""
    taps = [(l, "resid_post") for l in J]
    _, acts = h.run(prompt, taps=taps)
    norm, unembed = _norm_and_unembed(h.model)
    return {l: readout(h.model, acts[(l, "resid_post")][:, position].float() @ J[l].T) for l in J}

@torch.no_grad()
def jlens_vector(h, J_l, token_id): 
    """unit directon at layer l that the J lens associates with `token_id`"""
    _, unembed = _norm_and_unembed(h.model)
    v = J_l.T @ unembed.weight[token_id].to(J_l.dtype)
    return v / v.norm()

def save_jlens(J, path, meta=None):
    """Save {layer: J matrix} as one safetensors file; meta values are stored as strings."""
    tensors = {f"L{l}": m.contiguous().cpu() for l, m in J.items()}
    save_file(tensors, str(path), metadata={k: str(v) for k, v in (meta or {}).items()})


def load_jlens(path, device="cpu"):
    """Load {layer: J matrix} saved by save_jlens."""
    return {int(k[1:]): v for k, v in load_file(str(path), device=str(device)).items()}

