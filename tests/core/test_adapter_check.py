from dataclasses import replace

import pytest

from neurolens.adapters import base, get_adapter
from neurolens.core.runtime import Harness


def test_check_passes(lm):
    tok, model = lm
    assert Harness(model, tok).check_adapter() >= 0


def test_check_catches_wrong_adapter(lm, monkeypatch):
    """Point the MLP's writer at the attention block: the residual sum must break."""
    tok, model = lm
    a = get_adapter(model)
    bad = replace(a, mlp=a.attn, mlp_post_norm=a.attn_post_norm)
    monkeypatch.setitem(base._REGISTRY, model.config.model_type, bad)
    with pytest.raises(ValueError, match="adapter check failed"):
        Harness(model, tok)