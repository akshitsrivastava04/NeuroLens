"""Input attribution: gradient x input and gradient-norm saliency per token."""

EMBED = (0, "embed")

def input_attribution(h, prompt, metric):
    """Attribute metric (logits) to the input tokens"""
    value, acts, grads = h.run_with_grad(prompt, [EMBED], metric)
    e, g = acts[EMBED][0].detach(), grads[EMBED][0].detach()
    return {
        "value": float(value),
        "grad_x_input": (g * e).sum(-1),
        "saliency": g.norm(dim=-1)
    }

def label_tokens(tok, prompt, scores):
    """[(token_string, score), ...] in prompt order, for printing."""
    ids = tok(prompt)["input_ids"]
    return [(tok.decode([i]), float(s)) for i, s in zip(ids, scores)]