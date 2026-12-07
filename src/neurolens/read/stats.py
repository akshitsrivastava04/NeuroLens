"""Per-site activation statistics: compact, JSON-ready summaries for inspectors."""
import torch


@torch.no_grad()
def activation_stats(h, prompt, sites, positions=None, top_k=8, bins=32):
    """{"tokens": [...], "sites": {"layer:name": stats}} for each (layer, name) in `sites`.

    positions: token indices to include (default: all). Stats are over those tokens and all
    hidden dimensions; `token_norm` is per included token, in order.
    """
    _, acts = h.run(prompt, taps=list(sites))
    ids = h.tok(prompt)["input_ids"]
    pos = list(range(len(ids))) if positions is None else list(positions)
    out = {"tokens": [h.tok.decode([ids[i]]) for i in pos], "sites": {}}

    for site in sites:
        x = acts[site][0, pos].float()                       
        flat = x.flatten()
        peak = x.abs().amax(0)                              
        top = peak.topk(min(top_k, peak.numel()))
        lo, hi = flat.min().item(), flat.max().item()
        counts = torch.histc(flat, bins=bins, min=lo, max=hi) if hi > lo else \
            torch.tensor([float(flat.numel())] + [0.0] * (bins - 1))
        out["sites"][f"{site[0]}:{site[1]}"] = {
            "mean": flat.mean().item(),
            "std": flat.std().item() if flat.numel() > 1 else 0.0,
            "min": lo, "max": hi,
            "rms": flat.pow(2).mean().sqrt().item(),
            "token_norm": x.norm(dim=-1).tolist(),
            "top_dims": [{"dim": int(d), "abs_max": float(v)}
                         for v, d in zip(top.values, top.indices)],
            "histogram": {"min": lo, "max": hi, "counts": [int(c) for c in counts.tolist()]},
        }
    return out