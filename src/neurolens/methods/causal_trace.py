"""Causal tracing (Meng et al., 2023): noise the subject, restore one state at a time"""

import torch 
from neurolens.utils.progress import Progress

SITES = ("resid_post", "attn_out", "mlp_out")

def subject_positions(tok, prompt, subject): 
    """Token predictions whose charachters overlap the first occurance of `subject`"""
    start = prompt.index(subject)
    end = start + len(subject)
    offsets = tok(prompt, return_offsets_mapping=True)["offset_mapping"]
    pos = [i for i, (a, b) in enumerate(offsets) if a < end and b > start] 
    if not pos:
        raise ValueError(f"subject {subject!r} maps to no tokens")
    return pos

def _subject_noise(h, T, subj, n_samples, noise_scale, seed):
    """n_samples tensors (1, T, hidden): Gaussian on subject positions, zeros elsewhere"""
    g = torch.Generator().manual_seed(seed)
    std = noise_scale * h.adapter.module(h.model, "embed").weight.std().item()
    out = []
    for _ in range(n_samples): 
        n = torch.zeros(1, T, h.hidden)
        n[0, subj] = torch.randn(len(subj), h.hidden, generator=g) * std
        out.append(n.to(h.device))
    return out 

@torch.no_grad()
def causal_trace(h, prompt, subject, answer_id, sites=SITES, layers=None, window=1, n_samples=10, noise_scale=3.0, seed=0, progress=None, cancel=None):
    """Indirect effect of restoring each (site, layer, position) on p(answer)."""

    ids, _ = h._encode(prompt)
    T = ids.shape[1]
    layers = list(range(h.n_layers)) if layers is None else list(layers)
    subj = subject_positions(h.tok, prompt, subject)

    def prob(logits): 
        return logits[0, -1].softmax(-1)[answer_id].item()

    taps = [(l, s) for s in sites for l in layers]
    clean_logits, clean = h.run(prompt, taps=taps)
    noises = _subject_noise(h, T, subj, n_samples, noise_scale, seed)
    corrupt = lambda n, patches=None: h.run(prompt, patches=patches, adds={(0, "embed"): (n, None)})[0]
    p_corrupt = sum(prob(corrupt(n)) for n in noises) / n_samples
    p_ = Progress("causal_trace", len(sites) * len(layers) * T, progress, cancel)
    p_.check()

    effects = {}
    for s in sites:
        keys = [(l, s) for l in layers]
        grid = torch.zeros(len(layers), T)
        for i, l in enumerate(layers):
            lo = max(0, i - window // 2)
            hi = min(len(layers), i - window // 2 + window)     
            for p in range(T):
                patches = {k: (clean[k], [p] if lo <= j < hi else []) for j, k in enumerate(keys)}
                grid[i, p] = sum(prob(corrupt(n, patches)) for n in noises) / n_samples
                p_.step(site=s, layer=l, position=p)

        effects[s] = grid - p_corrupt
    return {"p_clean": prob(clean_logits), "p_corrupt": p_corrupt,
            "subject": subj, "layers": layers, "effects": effects}