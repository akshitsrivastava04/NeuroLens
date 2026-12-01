"""J++ lens: per-cluster ("expert") Jacobians, mixed with per-layer weights.

Clustering is used only during fitting; the result is one linear map per layer,
a drop-in replacement for the J-lens.
"""
import time 
import torch 

from interp_harness.methods.jlens import _row_grads
from interp_harness.read.cache import collect
from interp_harness.utils.kmeans import kmeans

def fit_centroids(h, prompts, layers, n_clusters=8, seed=0):
    """k-means centroids of each layer's source activations, ovber all positions"""
    sites = [(l, "resid_post") for l in layers]
    data = collect(h, prompts, sites, positions="all")
    return {l: kmeans(data["acts"][(l, "resid_post")].float(), n_clusters, seed=seed)[0]
            for l in layers}

def expert_jacobian_sums(h, prompt, layers, centroids, rows=None, batch_rows=1):
    """Like jacobian_sums, but split by the cluster of the source activation h_l[t].

    Returns ({layer: (E, n_rows, hidden)}, {layer: (E,) pair counts}).
    """
    final = (h.n_layers - 1, "resid_post")
    sources = [(l, "resid_post") for l in layers]
    _, acts, deltas = h.forward_with_deltas(prompt, taps=[final] + sources, add_sites=sources)

    out = acts[final][0]
    T = out.shape[0]
    rows = list(range(h.hidden)) if rows is None else list(rows)
    E = next(iter(centroids.values())).shape[0]

    labels, pairs = {}, {}
    n_after = torch.arange(T, 0, -1, device=out.device, dtype=torch.float32)
    for l in layers: 
        a = acts[(l, "resid_post")][0].detach()
        labels[l] = torch.cdist(a, centroids[l].to(a.device)).argmin(1)
        pairs[l] = torch.zeros(E, device=out.device).index_add_(0, labels[l], n_after)

    S = {l: torch.zeros(E, len(rows), h.hidden, device=h.device) for l in layers}
    inputs = list(deltas.values())
    for start in range(0, len(rows), batch_rows):
        chunk = rows[start:start + batch_rows]
        B = len(chunk)
        for l, g in zip(layers, _row_grads(out, inputs, chunk)):    
            per_cluster = torch.zeros(E, B, h.hidden, device=g.device)
            per_cluster.index_add_(0, labels[l], g.transpose(0, 1))  
            S[l][:, start:start + B] += per_cluster 
    return S, pairs

def fit_experts(h, prompts, layers, centroids, rows=None, batch_rows=1, verbose=False):
    """Mean Jacobian per cluster per layer. Returns ({layer: (E, n_rows, hidden)}, pair counts)."""
    tot_S, tot_p, t0 = None, None, time.time()
    for i, p in enumerate(prompts):
        S, pr = expert_jacobian_sums(h, p, layers, centroids, rows, batch_rows)
        if tot_S is None:
            tot_S, tot_p = S, pr
        else:
            tot_S = {l: tot_S[l] + S[l] for l in layers}
            tot_p = {l: tot_p[l] + pr[l] for l in layers}
        if verbose:
            print(f"[{i + 1}/{len(prompts)}] {time.time() - t0:.0f}s", flush=True)
    experts = {l: tot_S[l] / tot_p[l].clamp(min=1).view(-1, 1, 1) for l in layers}
    return experts, tot_p


def pair_weights(pairs):
    """Weights that make the expert mixture equal the plain J-lens."""
    return {l: p / p.sum() for l, p in pairs.items()}


def combine(experts, weights):
    """J_l = sum_c w[l][c] * J_c — one linear map per layer."""
    return {l: (weights[l].view(-1, 1, 1) * experts[l]).sum(0) for l in experts}