"""J++ expert weights: signed, unit-norm weights per layer that maximise readout
pass@k on labelled latent-variable items.

The objective and search follow the J++ authors' harness (Ayonrinde & Lindsey,
2026; github.com/safety-research/jpp_lens, Apache-2.0). Independent implementation.
"""

from dataclasses import dataclass
import torch
from neurolens.methods.lenses import _norm_and_unembed

@dataclass
class ReadoutItem:
    prompt: str
    intermediates: dict          
    group: str = "default"      
    position: int = -1          
    answer_id: int | None = None 

@dataclass
class PairTable:
    item: torch.Tensor
    candidates: torch.Tensor
    group: torch.Tensor
    n_groups: int

def build_pairs(items, device="cpu"):
    groups = sorted({it.group for it in items})
    item_idx, cands, grp = [], [], []
    for i, it in enumerate(items):
        for ids in it.intermediates.values():
            item_idx.append(i)
            cands.append(list(ids))
            grp.append(groups.index(it.group))
    width = max(len(c) for c in cands)
    cands = [c + [c[0]] * (width - len(c)) for c in cands]
    return PairTable(
        torch.tensor(item_idx, dtype=torch.long, device=device),
        torch.tensor(cands, dtype=torch.long, device=device),
        torch.tensor(grp, dtype=torch.long, device=device),
        len(groups),
    )

def readout_exclusion_mask(tok, vocab_size, keep_ids=()):
    """True for tokens with no letter or digit (the readout filter); keep_ids never excluded."""
    mask = torch.tensor([not any(ch.isalnum() for ch in tok.decode(i)) for i in range(vocab_size)])
    mask[list(keep_ids)] = False
    return mask

@torch.no_grad()
def transports(h, experts, items, position=-1):
    """{layer: (P, E, hidden)}: J_e · h_layer for every item and expert; one forward per item."""
    layers = list(experts)
    taps = [(l, "resid_post") for l in layers]
    acts = {l: [] for l in layers}
    for it in items:
        _, a = h.run(it.prompt, taps=taps)
        for l in layers:
            acts[l].append(a[(l, "resid_post")][0, it.position])
    return {
        l: torch.einsum("efh,ph->pef", experts[l].to(h.device), torch.stack(acts[l]).float())
        for l in layers
    }

@torch.no_grad()
def expert_logits(h, T):
    """(P, E, V) = W_U (g ⊙ T): exactly linear in T, so sum_e w_e L_e is the readout
    logits of the weighted transport times a positive per-item scalar (same ranks)."""
    norm, unembed = _norm_and_unembed(h.model)
    assert "RMSNorm" in type(norm).__name__, "linear trick needs an RMSNorm-then-linear head"
    return unembed((T * norm.weight).to(unembed.weight.dtype)).float()

def combine_logits(L, w):
    return torch.einsum("e,pev->pv", w, L)

def hit_margins(logits, pairs, k, excluded=None):
    """Per pair: (best candidate logit - k-th largest logit, logit std over the vocab).
    A pair is a hit (rank <= k) exactly when its margin >= 0."""
    spread = logits.std(dim=1).detach()
    if excluded is not None:
        logits = logits.masked_fill(excluded[None, :], float("-inf"))
    per_pair = logits[pairs.item]
    best = per_pair.gather(1, pairs.candidates).amax(1)
    kth = per_pair.topk(k, dim=1).values[:, -1]
    return best - kth, spread[pairs.item]

def macro_mean(values, pairs):
    """Mean within each group, then mean over groups: every task counts equally."""
    sums = torch.zeros(pairs.n_groups, device=values.device).index_add_(0, pairs.group, values)
    counts = torch.zeros(pairs.n_groups, device=values.device).index_add_(
        0, pairs.group, torch.ones_like(values))
    return (sums / counts).mean()


def exact_pass(margin, pairs):
    return float(macro_mean((margin >= 0).float(), pairs))


def soft_pass(margin, spread, pairs, temperature):
    return macro_mean(torch.sigmoid(margin / (temperature * spread)), pairs)

def starting_points(L, pairs, k, excluded=None, top_n=3):
    E = L.shape[1]
    scores = [exact_pass(hit_margins(L[:, e], pairs, k, excluded)[0], pairs) for e in range(E)]
    order = sorted(range(E), key=lambda e: (-scores[e], e))   # ties -> lower index
    best, top = torch.zeros(E), torch.zeros(E)
    best[order[0]] = 1.0
    top[order[:top_n]] = 1.0
    return {"uniform": torch.ones(E), "select_best": best, "mean_top": top}

@dataclass
class LayerWeights:
    weights: torch.Tensor
    train_pass: float
    start: str
    step: int 

def fit_layer_weights(L, pairs, k=10, excluded=None, steps=200, lr=0.05, temperature=0.1, exact_every=5, top_n=3):
    """Adam on the soft pass from every start; return the iterate with the best
    exact pass (ties broken by the soft pass)."""
    best = None
    for name, w0 in starting_points(L, pairs, k, excluded, top_n).items():
        w = (w0 / w0.norm()).to(L.device).clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        for step in range(steps + 1):
            u = w / w.norm()
            margin, spread = hit_margins(combine_logits(L, u), pairs, k, excluded)
            soft = soft_pass(margin, spread, pairs, temperature)
            if step % exact_every == 0 or step == steps:
                key = (exact_pass(margin.detach(), pairs), float(soft.detach()))
                if best is None or key > best[0]:
                    best = (key, LayerWeights(u.detach().cpu(), key[0], name, step))
            if step == steps:
                break
            opt.zero_grad()
            (-soft).backward()
            opt.step()
    return best[1]

def fit_expert_weights(h, experts, items, k=10, filter_readout=True, **search):
    """{layer: LayerWeights} for experts {layer: (E, hidden, hidden)} (full rows)."""
    pairs = build_pairs(items, h.device)
    excluded = None
    if filter_readout:
        keep = pairs.candidates.flatten().tolist()
        excluded = readout_exclusion_mask(h.tok, h.adapter.module(h.model, "unembed").out_features, keep).to(h.device)
    T = transports(h, experts, items)
    out = {}
    for l in experts:
        L = expert_logits(h, T[l])          # (P, E, V): freed after each layer
        out[l] = fit_layer_weights(L, pairs, k, excluded, **search)
        del L
    return out