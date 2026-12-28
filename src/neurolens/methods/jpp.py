"""J++ lens: per-cluster ("expert") Jacobians, mixed with per-layer weights.

Clustering is used only during fitting; the result is one linear map per layer,
a drop-in replacement for the J-lens.
"""
import time 
import torch 
from neurolens.utils.progress import Progress, print_progress

from neurolens.methods.jlens import _row_grads, kept_positions
from neurolens.utils.router import fit_router
from neurolens.core.lrp import RLENS

def fit_routers(h, prompts, layers, n_clusters=8, dim=64, skip_first=16, seed=0, progress=None, cancel=None):
    """One frozen router per layer, fitted on pooled kept-position activations."""
    taps = [(l, "resid_post") for l in layers]
    pooled = {l: [] for l in layers}
    pg = Progress("fit_routers", len(prompts), progress, cancel)
    pg.check()
    for p in prompts:
        _, acts = h.run(p, taps=taps)
        keep = kept_positions(acts[taps[0]].shape[1], skip_first).to(h.device)
        for l in layers:
            pooled[l].append(acts[(l, "resid_post")][0, keep].cpu())
        pg.step()
    return {l: fit_router(torch.cat(pooled[l]), n_clusters, dim, seed) for l in layers}


def expert_jacobian_sums(h, prompt, layers, routers, skip_first=16, rows=None, batch_rows=1, lrp=None):
    """Per-cluster row sums over kept sources t (cotangent on kept targets t').

    Returns ({layer: (E, n_rows, hidden)}, {layer: (E,) kept-position counts}).
    """
    final = (h.n_layers - 1, "resid_post")
    sources = [(l, "resid_post") for l in layers]
    _, acts, deltas = h.forward_with_deltas(prompt, taps=[final] + sources, add_sites=sources, lrp=lrp)

    out = acts[final][0]
    T = out.shape[0]
    keep = kept_positions(T, skip_first).to(out.device)
    target = torch.zeros(T, dtype=torch.bool, device=out.device)
    target[keep] = True

    rows = list(range(h.hidden)) if rows is None else list(rows)
    E = routers[layers[0]].centroids.shape[0]
    labels, counts = {}, {}
    for l in layers:
        labels[l] = routers[l].assign(acts[(l, "resid_post")][0, keep].detach())
        counts[l] = torch.bincount(labels[l], minlength=E)

    S = {l: torch.zeros(E, len(rows), h.hidden, device=h.device) for l in layers}
    inputs = list(deltas.values())
    for start in range(0, len(rows), batch_rows):
        chunk = rows[start:start + batch_rows]
        B = len(chunk)
        for l, g in zip(layers, _row_grads(out, inputs, chunk, target)):   
            per = torch.zeros(E, B, h.hidden, device=g.device)
            per.index_add_(0, labels[l], g[:, keep].transpose(0, 1).float())     
            S[l][:, start:start + B] += per
    return S, counts

def fit_experts(h, prompts, layers, routers, skip_first=16, min_positions=50,
                rows=None, batch_rows=1, verbose=False, lrp=RLENS, progress=None, cancel=None):
    """Experts = per-cluster row sums / kept-position counts. Clusters with fewer than
    `min_positions` fall back to the pooled Jacobian. Returns (experts, counts, fallback)."""
    if verbose and progress is None:
        progress = print_progress
    pg = Progress("fit_experts", len(prompts), progress, cancel)
    pg.check()
    tot_S, tot_c = None, None
    for i, p in enumerate(prompts):
        S, c = expert_jacobian_sums(h, p, layers, routers, skip_first, rows, batch_rows, lrp=lrp)
        if tot_S is None:
            tot_S, tot_c = S, c
        else:
            tot_S = {l: tot_S[l] + S[l] for l in layers}
            tot_c = {l: tot_c[l] + c[l] for l in layers}
        pg.step()

    experts, fallback = {}, {}
    for l in layers:
        c = tot_c[l].to(tot_S[l])
        pooled = tot_S[l].sum(0) / c.sum().clamp(min=1)
        ex = tot_S[l] / c.clamp(min=1).view(-1, 1, 1)
        fb = tot_c[l] < min_positions
        ex[fb] = pooled                           
        experts[l], fallback[l] = ex, fb
    return experts, tot_c, fallback

def count_weights(counts):
    """Weights that make the expert mixture equal the pooled (masked) Jacobian."""
    return {l: c.float() / c.sum() for l, c in counts.items()}


def combine(experts, weights):
    """J_l = sum_c w[l][c] * J_c — one linear map per layer."""
    return {l: (weights[l].to(experts[l]).view(-1, 1, 1) * experts[l]).sum(0) for l in experts}