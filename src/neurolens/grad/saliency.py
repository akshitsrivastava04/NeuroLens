"""Input attribution per token: gradient x input, gradient-norm saliency, integrated gradients."""
import heapq
import warnings

import torch
from neurolens.utils.tokens import token_texts
from neurolens.utils.progress import Progress

EMBED = (0, "embed")

def input_attribution(h, prompt, metric):
    """Attribute metric (logits) to the input tokens"""
    value, acts, grads = h.run_with_grad(prompt, [EMBED], metric)
    e, g = acts[EMBED][0].detach(), grads[EMBED][0].detach()
    return {
        "value": float(value),
        "grad_x_input": (g.float() * e.float()).sum(-1),
        "saliency": g.norm(dim=-1)
    }

def label_tokens(tok, prompt, scores):
    """[(token_string, score), ...] in prompt order, for printing."""
    ids = tok(prompt)["input_ids"]
    return [(t, float(s)) for t, s in zip(token_texts(tok, ids), scores)]

def _baseline(h, x, baseline):
    """The start of the path, shaped like prompt's embedding x: (1, T, hidden)"""
    if torch.is_tensor(baseline):
        return baseline.to(x).expand_as(x)
    if baseline == "zero":
        return torch.zeros_like(x)
    if baseline == "mean":
        emb = h.adapter.module(h.model, "embed")
        scale = getattr(emb, "embed_scale", 1.0)
        return (emb.weight.detach().mean(0) * scale).to(x).expand_as(x)
    raise ValueError(f"baseline must be 'mean', 'zero' or a tensor, got {baseline!r}")

def integrated_gradients(h, prompt, metric, baseline="mean", keep_first=True, tol=0.05, max_calls=200,
                         progress=None, cancel=None):
    """Integrated gradients (Sundararajan et al., 2017) of metric(logits), one score per token.

    baseline: "mean" (average token embedding), "zero", or a tensor that expands to (1, T, hidden).
    keep_first: leave the first token unchanged on the path, so it scores 0. It is often an
        attention sink, and moving it can make the output jump.
    Steps are adaptive: the path is split where its error is largest until the summed error is
    below tol * max(|value - baseline_value|, 1), or max_calls gradients are used (converged=False).
    """
    x = h.run(prompt, taps=[EMBED])[1][EMBED].detach()
    b = _baseline(h, x, baseline).clone()
    if keep_first and x.shape[1] > 1:
        b[:, 0] = x[:, 0]
    p = Progress("integrated_gradients", max_calls, progress, cancel)
    p.check()

    def at(t):
        """(t, metric, d metric / dt split by token) at one point of the path."""
        value, _, grads = h.run_with_grad(prompt, [EMBED], metric, patches={EMBED: (b + t * (x - b), None)})
        p.step()
        return t, float(value), ((x - b).double() * grads[EMBED].double())[0].sum(-1)

    def piece(lo, mid, hi):
        """Simpson's rule on [lo, hi]; its error is what the scores miss of the real change."""
        scores = (hi[0] - lo[0]) / 6 * (lo[2] + 4 * mid[2] + hi[2])
        error = abs(hi[1] - lo[1] - float(scores.sum()))
        return -error, lo[0], (lo, mid, hi, scores)       # heapq pops the smallest: largest error

    start, end = at(0.0), at(1.0)
    change = end[1] - start[1]
    limit = tol * max(abs(change), 1.0)
    heap = [piece(start, at(0.5), end)]
    while (error := -sum(e for e, _, _ in heap)) > limit and p.done + 2 <= max_calls:
        lo, mid, hi, _ = heapq.heappop(heap)[2]
        heapq.heappush(heap, piece(lo, at((lo[0] + mid[0]) / 2), mid))
        heapq.heappush(heap, piece(mid, at((mid[0] + hi[0]) / 2), hi))
    if error > limit:
        warnings.warn(f"integrated_gradients did not converge in {p.done} gradient calls "
                      f"(error {error:.3g}, limit {limit:.3g}); do not trust the scores")

    scores = sum(q[2][3] for q in heap)
    return {
        "scores": scores.float(),
        "value": end[1],
        "baseline_value": start[1],
        "gap": change - float(scores.sum()),
        "error": error,
        "converged": error <= limit,
        "calls": p.done,
    }
