"""Collect activations over many prompts: in memory, or streamed to an ActivationWriter."""

import torch 

def _select(seq, positions):
    if positions == "all":
        return torch.arange(seq)
    if positions == "last":
        return torch.tensor([seq - 1])
    return torch.tensor([p % seq for p in positions])

@torch.no_grad()
def collect(h, prompts, sites, positions="last", writer=None):
    """One forward pass per prompt, tapping all `sites`, keeping only `positions`.

    Without writer: returns {"acts": {site: (rows, hidden)}, "prompt_idx": (rows,), "pos": (rows,)}.
    With writer: streams rows to disk and returns None.
    """
    rows = {s: [] for s in sites}
    prompt_idx, pos_all, tokens = [], [], []     

    for i, prompt in enumerate(prompts):
        _, acts = h.run(prompt, taps=sites)
        seq = acts[sites[0]].shape[1]
        pos = _select(seq, positions)
        picked = {s: acts[s][0, pos.to(h.device)] for s in sites}

        if writer is not None:      
            writer.add(picked, pos)
        else:                    
            for s in sites:
                rows[s].append(picked[s].cpu())
            prompt_idx.append(torch.full((len(pos),), i))
            pos_all.append(pos)
            tokens.append(h._encode(prompt)[0][0].cpu()[pos])

    if writer is not None:
        return None
    return {
        "acts": {s: torch.cat(rows[s]) for s in sites},
        "prompt_idx": torch.cat(prompt_idx),
        "pos": torch.cat(pos_all),
        "token_id": torch.cat(tokens),     
    }