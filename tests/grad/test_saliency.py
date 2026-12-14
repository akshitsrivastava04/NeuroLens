import torch

from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness
from neurolens.grad.attribution import logit_diff
from neurolens.grad.saliency import input_attribution, label_tokens

PROMPT = "The Eiffel Tower is in the city of"

def _metric(tok):
    good, bad = (tok.encode(w, add_special_tokens=False)[0] for w in (" Paris", " London"))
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