"""Side effects of a steering vector: how much it changes predictions on unrelated text."""

import torch 
import torch.nn.functional as F 

from neurolens.utils.progress import Progress

def _damage(base, steered, ids):
    """Per-text sums: [KL (base || steered), changed top tokens, extra loss on the text's own next tokens]"""
    p, q = base[0].float().log_softmax(-1), steered[0].float().log_softmax(-1)
    nxt = ids[0, 1:, None]
    return torch.stack([
        F.kl_div(q, p, log_target=True, reduction="sum"), 
        (p.argmax(-1) != q.argmax(-1)).sum(), 
        (p[:-1].gather(-1, nxt) - q[:-1].gather(-1, nxt)).sum(),
    ]).double().cpu()

@torch.no_grad()
def side_effects(h, texts, site, vector, alphas=(1.0,), n_random=5, metric=None, prompts=None, seed=0,
                 progress=None, cancel=None):
    """{alpha: {name: value, name + "_random": mean over random vectors of the same length}}.

    texts: ordinary text that has nothing to do with the steering. Names, averaged over their tokens:
      kl: KL(unsteered || steered) of the next-token distribution, in nats
      top1_changed: share of tokens where the most likely next token changes
      loss_increase: extra loss (nats per token) on the text itself; exp() of it multiplies perplexity
    metric, prompts: optionally, what the vector is for. Adds "effect", the mean change of
        metric(logits) on `prompts`, to weigh against the damage.
    """

    texts, prompts = list(texts), list(prompts or [])
    if (metric is None) != (not prompts):
        raise ValueError("pass metric and prompts together")

    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(n_random, h.hidden, generator=g)
    vectors = [vector.float().cpu()] + list(noise / noise.norm(dim=-1, keepdim=True) * vector.float().cpu().norm())
    runs = [(a, i) for a in alphas for i in range(len(vectors))]
    total = {r: torch.zeros(3, dtype=torch.double) for r in runs}
    effect = {r: 0.0 for r in runs}

    p = Progress("side_effects", len(texts) + len(prompts), progress, cancel)
    p.check()

    def steered(prompt, a, i):
        return h.run(prompt, adds={site: (a * vectors[i], None)})[0]

    n_tok = n_next = 0
    for text in texts:
        ids, _ = h._encode(text)
        n_tok, n_next = n_tok + ids.shape[1], n_next + ids.shape[1] - 1
        base = h.run(text)[0]
        for a, i in runs:
            total[(a, i)] += _damage(base, steered(text, a, i), ids)
        p.step()
    for prompt in prompts:
        base = float(metric(h.run(prompt)[0]))
        for a, i in runs:
            effect[(a, i)] += (float(metric(steered(prompt, a, i))) - base) / len(prompts)
        p.step()

    out = {}
    for a in alphas:
        rows = torch.stack([total[(a, i)] / torch.tensor([n_tok, n_tok, max(n_next, 1)]) for i in range(len(vectors))])
        names = ["kl", "top1_changed", "loss_increase"]
        if metric is not None:
            rows = torch.cat([rows, torch.tensor([[effect[(a, i)]] for i in range(len(vectors))])], 1)
            names.append("effect")
        out[a] = {n: rows[0, j].item() for j, n in enumerate(names)}
        if n_random:
            out[a] |= {n + "_random": rows[1:, j].mean().item() for j, n in enumerate(names)}
    return out