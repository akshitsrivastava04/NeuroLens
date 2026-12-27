"""An edge add must reach one norm only: checked against a pre-hook on that norm of the stock model."""
from operator import attrgetter

import pytest
import torch
from transformers import AutoModelForCausalLM, Gemma2Config, GPT2Config, LlamaConfig

from neurolens.core.runtime import Harness
from neurolens.grad.eap import edge_attribution_patching

SMALL = {"vocab_size": 200, "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4}
CONFIGS = {
    "llama": LlamaConfig(**SMALL, intermediate_size=64, num_key_value_heads=2),
    "gpt2": GPT2Config(vocab_size=200, n_embd=32, n_layer=3, n_head=4),
    "gemma2": Gemma2Config(**SMALL, intermediate_size=64, num_key_value_heads=2, head_dim=8, query_pre_attn_scalar=8),
}
IDS = torch.randint(0, 200, (1, 9), generator=torch.Generator().manual_seed(0))


def _harness(family, **kw):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(CONFIGS[family], attn_implementation="eager").eval()
    return Harness(model, None, check=False, **kw)


def _stock(h, site, delta):
    """Logits of the stock model when only the norm behind `site` reads stream + delta."""
    layer, name = site
    if name == "readout_in":
        norm = h.adapter.module(h.model, "final_norm")
    else:
        part = h.adapter.attn_norm if name == "attn_in" else h.adapter.mlp_norm
        norm = attrgetter(part)(h.adapter.module(h.model, "layers")[layer])
    handle = norm.register_forward_pre_hook(lambda _m, args: (args[0] + delta, *args[1:]))
    try:
        return h.model(input_ids=IDS, use_cache=False).logits
    finally:
        handle.remove()


@pytest.mark.parametrize("family", sorted(CONFIGS))
@pytest.mark.parametrize("site", [(0, "attn_in"), (1, "attn_in"), (1, "mlp_in"), (2, "mlp_in"), (3, "readout_in")])
def test_edge_add_reaches_only_its_norm(family, site):
    h = _harness(family)
    d = torch.randn(32, generator=torch.Generator().manual_seed(1))
    got, _ = h.run(IDS, adds={site: (d, None)})
    want = _stock(h, site, d)
    assert (want - h.model(input_ids=IDS, use_cache=False).logits).abs().max() > 1e-3
    assert torch.allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("family", sorted(CONFIGS))
def test_eap_gradient_is_the_gradient_of_that_edge(family):
    """dm/d(what each norm reads), against autograd through the stock model with a pre-hook."""
    h = _harness(family)
    other = IDS.clone()
    other[0, 2] = 7
    def metric(logits):
        return logits[0, -1, 5] - logits[0, -1, 9]
    scores, S, R = edge_attribution_patching(h, IDS, other, metric)
    _, clean = h.run(IDS, taps=S)
    _, corrupt = h.run(other, taps=S)
    for u, v in (((0, "embed"), (1, "attn_in")), ((0, "attn_out"), (1, "mlp_in")), ((1, "mlp_out"), (3, "readout_in"))):
        zero = torch.zeros(1, 9, 32, requires_grad=True)
        (g,) = torch.autograd.grad(metric(_stock(h, v, zero)), zero)
        want = ((corrupt[u] - clean[u]) * g).sum().item()
        assert scores[S.index(u), R.index(v)].item() == pytest.approx(want, rel=1e-3, abs=1e-6)


def test_compiled_gradients_work_at_a_second_length():
    """The harness's first call takes gradients; a later prompt has another length."""
    site, compiled, eager = (1, "resid_post"), _harness("llama", compile=True), _harness("llama")
    for ids in (IDS, IDS[:, :6]):
        _, _, got = compiled.run_with_grad(ids, [site], lambda x: x[0, -1, 5])
        _, _, want = eager.run_with_grad(ids, [site], lambda x: x[0, -1, 5])
        assert torch.allclose(got[site], want[site], atol=1e-6)