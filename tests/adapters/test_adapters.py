from types import SimpleNamespace

import pytest
import torch

from interp_harness.adapters import base
from interp_harness.adapters.base import LLAMA_LIKE, get_adapter, register_adapter
from interp_harness.core.runtime import Harness

PROMPT = "The Eiffel Tower is in the city of"


def test_adapter_finds_modules(lm):
    tok, model = lm
    a = get_adapter(model)
    assert a.module(model, "embed") is model.model.embed_tokens
    assert a.module(model, "final_norm") is model.model.norm
    assert a.module(model, "unembed") is model.lm_head


def test_unknown_family_fails_clearly():
    fake = SimpleNamespace(config=SimpleNamespace(model_type="toy"))
    with pytest.raises(ValueError, match="register_adapter"):
        get_adapter(fake)


def test_register_adapter(monkeypatch):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))     # don't leak into other tests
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
