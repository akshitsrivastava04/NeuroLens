import pytest
import torch

from neurolens.utils.tokens import first_token
from neurolens.core.runtime import Harness
from neurolens.grad.attribution import logit_diff
from neurolens.methods.heads import _logit_dir
from neurolens.methods.neurons import mark_token, max_activating, neuron_dla, top_neurons

PROMPT = "The Eiffel Tower is in the city of"
TEXTS = [PROMPT, "The capital of India is New Delhi", "Water boils at one hundred degrees",
         "She opened the old book and began to read"]

def _down(h, layer):
    a = h.adapter
    return h.model.get_submodule(f"{a.layers}.{layer}.{a.mlp}.{a.mlp_down}")

def _hf(h, layer, prompt, edit=None):
    """Stock HF run with a hook on the down projection: (logits, its input)"""
    seen = {}

    def hook(_, args):
        seen["x"] = args[0] if edit is None else edit(args[0])
        return (seen["x"], )

    handle = _down(h, layer).register_forward_pre_hook(hook)
    try: 
        ids, mask = h._encode(prompt)
        logits = h.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    finally: 
        handle.remove()
    return logits, seen["x"]

def _close(a, b, rtol=1e-3):
    return torch.allclose(a, b, atol=rtol * b.abs().max().item())

def test_mlp_act_matches_hf(lm):
    tok, model = lm
    h = Harness(model, tok)
    layers = [0, h.n_layers // 2, h.n_layers - 1]
    _, acts = h.run(PROMPT, taps=[(l, "mlp_act") for l in layers])
    for l in layers:
        got = acts[(l, "mlp_act")]
        assert got.shape == h._site_shape((l, "mlp_act"), got.shape[1])
        assert _close(got, _hf(h, l, PROMPT)[1])


def test_neuron_ablation_matches_hf(lm):
    """Zeroing the strongest neuron at the last token only."""
    tok, model = lm
    h = Harness(model, tok)
    l = h.n_layers // 2
    clean, acts = h.run(PROMPT, taps=[(l, "mlp_act")])
    x = acts[(l, "mlp_act")]
    T = x.shape[1]
    n = x[0, -1].abs().argmax().item()
    got, _ = h.run(PROMPT, patches={(l, "mlp_act"): (torch.zeros_like(x), h.neuron_mask(T, [n], [T - 1]))})

    def zero(v):
        v = v.clone()
        v[0, -1, n] = 0
        return v

    ref, _ = _hf(h, l, PROMPT, zero)
    assert _close(got, ref)
    assert not torch.equal(got[0, -1], clean[0, -1])


def test_neuron_gradient_matches_hf(lm):
    tok, model = lm
    h = Harness(model, tok)
    good, bad = (first_token(tok, w) for w in (" Paris", " London"))
    metric = logit_diff(good, bad)
    site = (h.n_layers // 2, "mlp_act")
    _, _, grads = h.run_with_grad(PROMPT, [site], metric)
    logits, x = _hf(h, site[0], PROMPT, lambda v: v.detach().requires_grad_(True))
    (ref,) = torch.autograd.grad(metric(logits), x)
    assert _close(grads[site], ref, 5e-3)


def test_neuron_dla_sums_to_mlp_out(lm):
    tok, model = lm
    h = Harness(model, tok)
    good, bad = (first_token(tok, w) for w in (" Paris", " London"))
    L = h.n_layers
    dla = neuron_dla(h, PROMPT, good, bad)
    _, acts = h.run(PROMPT, taps=[(l, "mlp_out") for l in range(L)])
    _, last = h.run(PROMPT, taps=[(L - 1, "resid_post")])
    d = _logit_dir(h, last, good, bad, -1)
    for l in range(L):
        ref = acts[(l, "mlp_out")][0, -1].float() @ d
        bias = _down(h, l).bias
        total = dla[l].sum() + (bias.float() @ d if bias is not None else 0)
        assert abs(total - ref) < 1e-3 * max(1.0, dla[l].abs().sum().item()), l

    top = top_neurons(dla, 5)
    assert len(top) == 5 and abs(top[0][2]) == max(s.abs().max().item() for s in dla.values())


@pytest.mark.parametrize("largest", [True, False])
def test_max_activating_matches_hf(lm, largest):
    tok, model = lm
    h = Harness(model, tok)
    neurons = [(0, 3), (h.n_layers - 1, 0), (h.n_layers - 1, 7)]
    got = max_activating(h, TEXTS, neurons, k=3, largest=largest)
    for l, n in neurons:
        ref = []
        for i, t in enumerate(TEXTS):
            a = _hf(h, l, t)[1][0, 1:, n]
            v, j = a.max(0) if largest else a.min(0)
            ref.append((v.item(), i, j.item() + 1))
        ref = sorted(ref, reverse=largest)[:3]
        assert [(e["text"], e["pos"]) for e in got[(l, n)]] == [(i, p) for _, i, p in ref]
        assert all(abs(e["value"] - r[0]) < 1e-3 * max(1.0, abs(r[0])) for e, r in zip(got[(l, n)], ref))


def test_mark_token(lm):
    tok, _ = lm
    ids = tok(PROMPT)["input_ids"]
    out = mark_token(tok, PROMPT, len(ids) - 1, window=2)
    assert out.endswith(f"[[{tok.decode([ids[-1]])}]]")
