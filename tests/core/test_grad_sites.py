import torch

from neurolens.core.runtime import Harness


def test_run_with_grad_on_head_site(lm):
    tok, model = lm
    h = Harness(model, tok)
    l = h.n_layers // 2
    site = (l, "attn_z")
    _, acts, grads = h.run_with_grad("The Eiffel Tower is in", [site], lambda lg: lg[0, -1].sum())
    assert grads[site].shape == acts[site].shape
    assert grads[site].abs().sum() > 0
