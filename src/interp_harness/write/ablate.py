import torch 

def mean_activation(h, prompts, site, position=None):
    """Average of `site` over prompts and positions (or one position)"""
    total, count = torch.zeros(h.hidden, device=h.device), 0 
    for p in prompts:
        _, acts = h.run(p, taps=[site])
        a = acts[site][0]
        if position is not None:
            a = a[[position]]
        total += a.sum(0)
        count += a.shape[0]
    return total / count 

def zero_ablate(h, prompt, site, positions=None):
    logits, _ = h.run(prompt, patches={site: (torch.zeros(h.hidden, device=h.device), positions)})
    return logits 

def mean_ablate(h, prompt, site, reference_prompts, positions=None):
    mean = mean_activation(h, reference_prompts, site)
    logits, _ = h.run(prompt, patches={site: (mean, positions)})
    return logits

def resample_ablate(h, prompt, site, source_prompt, positions=None):
    _, acts = h.run(source_prompt, taps=[site])
    src = acts[site]
    n_tok = h.tok(prompt, return_tensors="pt")["input_ids"].shape[1]
    if src.shape[1] != n_tok:
        raise ValueError("resample source must tokenize to the same length as the prompt")
    logits, _ = h.run(prompt, patches={site: (src, positions)})
    return logits