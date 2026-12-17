from types import SimpleNamespace

import pytest
import torch

from neurolens.adapters import base
from neurolens.adapters.base import (
    LLAMA_LIKE, get_adapter, is_supported, register_adapter, supported_families,
)
from neurolens.core.runtime import Harness

PROMPT = "The Eiffel Tower is in the city of"


def test_adapter_finds_modules(lm):
    tok, model = lm
    a = get_adapter(model)
    assert a.module(model, "embed") is model.get_input_embeddings()
    assert a.module(model, "unembed") is model.get_output_embeddings()
    assert len(a.module(model, "layers")) == model.config.num_hidden_layers


def test_unknown_family_fails_clearly():
    fake = SimpleNamespace(config=SimpleNamespace(model_type="toy"))
    with pytest.raises(ValueError, match="register_adapter"):
        get_adapter(fake)


def test_register_adapter(monkeypatch):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))     
    register_adapter("toy", LLAMA_LIKE)
    assert get_adapter(SimpleNamespace(config=SimpleNamespace(model_type="toy"))) is LLAMA_LIKE


def test_resid_pre_aliases(lm):
    tok, model = lm
    h = Harness(model, tok)
    taps = [(0, "resid_pre"), (0, "embed"), (3, "resid_pre"), (2, "resid_post")]
    _, acts = h.run(PROMPT, taps=taps)
    assert torch.equal(acts[(0, "resid_pre")], acts[(0, "embed")])
    assert torch.equal(acts[(3, "resid_pre")], acts[(2, "resid_post")])


def test_two_names_one_node_refused(lm):
    tok, model = lm
    h = Harness(model, tok)
    v = torch.zeros(h.hidden, device=h.device)
    with pytest.raises(ValueError, match="same graph node"):
        h.run(PROMPT, adds={(3, "resid_pre"): (v, None), (2, "resid_post"): (v, None)})

def test_supported_families_lists_registry(monkeypatch):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))
    assert supported_families() == sorted(["gpt2", "llama", "mistral", "qwen2", "qwen3", "gemma3_text", "gemma2"])
    register_adapter("toy", LLAMA_LIKE)
    assert "toy" in supported_families()


def test_is_supported():
    yes = SimpleNamespace(config=SimpleNamespace(model_type="qwen2"))
    no = SimpleNamespace(config=SimpleNamespace(model_type="toy"))
    assert is_supported(yes) and not is_supported(no)
