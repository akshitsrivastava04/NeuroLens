import numpy as np
import pytest
import torch

from neurolens.utils.tokens import first_token
from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness
from neurolens.grad.attribution import logit_diff
from neurolens.grad.saliency import EMBED, _baseline, input_attribution, integrated_gradients, label_tokens

PROMPT = "The Eiffel Tower is in the city of"

def _metric(tok):
    good, bad = (first_token(tok, w) for w in (" Paris", " London"))
    return good, bad, logit_diff(good, bad)

def test_matches_autograd_reference(lm):
    tok, model = lm
    h = Harness(model, tok)
    good, bad, metric = _metric(tok)
    r = input_attribution(h, PROMPT, metric)

    ids, mask = h._encode(PROMPT)
    e = get_adapter(model).module(model, "embed")(ids).detach().requires_grad_(True)
    logits = model(inputs_embeds=e, attention_mask=mask).logits
    m = logits[0, -1, good] - logits[0, -1, bad]
    (g,) = torch.autograd.grad(m, e)

    assert abs(r["value"] - m.item()) < 1e-3
    ref_gxi = (g * e).sum(-1)[0].detach()
    assert torch.allclose(r["grad_x_input"], ref_gxi, atol=1e-3 * ref_gxi.abs().max().item())
    assert torch.allclose(r["saliency"], g[0].norm(dim=-1), rtol=1e-3)


def test_shapes_and_labels(lm):
    tok, model = lm
    h = Harness(model, tok)
    _, _, metric = _metric(tok)
    r = input_attribution(h, PROMPT, metric)
    T = len(tok(PROMPT)["input_ids"])
    assert r["grad_x_input"].shape == (T,) and r["saliency"].shape == (T,)
    assert (r["saliency"] >= 0).all()
    assert len(label_tokens(tok, PROMPT, r["grad_x_input"])) == T

def test_integrated_gradients_matches_autograd_reference(lm):
    """5 calls = Simpson's rule on two halves; same points, gradients from the stock HF model."""
    tok, model = lm
    h = Harness(model, tok)
    good, bad, metric = _metric(tok)
    with pytest.warns(UserWarning, match="did not converge"):
        r = integrated_gradients(h, PROMPT, metric, tol=0.0, max_calls=5)
    assert r["calls"] == 5 and not r["converged"]

    ids, mask = h._encode(PROMPT)
    embed = get_adapter(model).module(model, "embed")
    x = embed(ids).detach()
    b = torch.stack([embed(c[None])[0].detach().double().sum(0)
                     for c in torch.arange(embed.weight.shape[0], device=ids.device).split(8192)]).sum(0)
    b = (b / embed.weight.shape[0]).to(x).expand_as(x).clone()
    b[:, 0] = x[:, 0]
    ref = torch.zeros(x.shape[1], device=x.device)
    for t, w in ((0.0, 1), (0.25, 4), (0.5, 2), (0.75, 4), (1.0, 1)):
        e = (b + t * (x - b)).requires_grad_(True)
        logits = model(inputs_embeds=e, attention_mask=mask).logits
        (g,) = torch.autograd.grad(logits[0, -1, good] - logits[0, -1, bad], e)
        ref += w / 12 * ((x - b) * g)[0].sum(-1)
    assert torch.allclose(r["scores"], ref, atol=5e-3 * ref.abs().max().item())


def test_integrated_gradients_completeness(lm):
    """Scores add up to the real metric change, measured by separate forward passes."""
    tok, model = lm
    h = Harness(model, tok)
    _, _, metric = _metric(tok)
    r = integrated_gradients(h, PROMPT, metric)
    x = h.run(PROMPT, taps=[EMBED])[1][EMBED]
    b = _baseline(h, x, "mean").clone()
    b[:, 0] = x[:, 0]
    start = float(metric(h.run(PROMPT, patches={EMBED: (b, None)})[0]))
    change = float(metric(h.run(PROMPT)[0])) - start
    assert r["converged"], f"error {r['error']:.3f} after {r['calls']} calls"
    assert abs(change - r["scores"].sum().item()) <= 0.05 * max(abs(change), 1.0) + 1e-2
    assert r["scores"][0] == 0


def test_integrated_gradients_baselines(lm):
    """Starting at the prompt itself gives zero; an unknown name is refused."""
    tok, model = lm
    h = Harness(model, tok)
    _, _, metric = _metric(tok)
    x = h.run(PROMPT, taps=[EMBED])[1][EMBED]
    r = integrated_gradients(h, PROMPT, metric, baseline=x)
    assert r["scores"].abs().max() == 0 and r["calls"] == 3
    with pytest.raises(ValueError, match="baseline"):
        integrated_gradients(h, PROMPT, metric, baseline="median")