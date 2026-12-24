"""Families verified on tiny random-weight models: parity and site structure, no model download.

Random weights can't test behaviour (e.g. factual recall), only that the adapter finds the
right graph nodes, so these families get structural tests rather than the full suite."""
import pytest
import torch
from transformers import AutoTokenizer, MistralConfig, MistralForCausalLM

from neurolens.core.runtime import Harness

TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"         
PROMPT = "The Eiffel Tower is in the city of"
FAMILIES = {"mistral": (MistralConfig, MistralForCausalLM)}


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER)


def _tiny(family, tok):
    cfg_cls, model_cls = FAMILIES[family]
    torch.manual_seed(0)
    cfg = cfg_cls(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    return model_cls(cfg).eval()


def _sites(structure):
    out = list(structure["embed"]["sites"])
    for layer in structure["layers"]:
        out += layer["sites"]
    return out + structure["head"]["sites"]


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_parity_and_every_site(family, tok):
    model = _tiny(family, tok)
    assert model.config.model_type == family
    h = Harness(model, tok)
    s = h.structure()
    sites = _sites(s)
    logits, acts = h.run(PROMPT, taps=[(x["layer"], x["name"]) for x in sites])
    ids, mask = h._encode(PROMPT)
    ref = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    assert torch.allclose(logits, ref, atol=1e-4 * ref.abs().max().item())
    T = ids.shape[1]
    for x in sites:
        want = {"head": (1, s["n_heads"], T, s["head_dim"]), "neuron": (1, T, 128)}.get(x["kind"], (1, T, 64))
        assert acts[(x["layer"], x["name"])].shape == want, x


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_edge_add_touches_only_its_reader(family, tok):
    model = _tiny(family, tok)
    h = Harness(model, tok)
    L, stream = h.n_layers, (h.n_layers - 1, "resid_post")
    base_logits, base = h.run(PROMPT, taps=[stream])
    d = torch.randn(64, generator=torch.Generator().manual_seed(1))
    logits, acts = h.run(PROMPT, taps=[stream], adds={(L, "readout_in"): (d, None)})
    assert torch.equal(acts[stream], base[stream])
    assert not torch.allclose(logits, base_logits)