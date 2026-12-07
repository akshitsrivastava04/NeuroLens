import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neurolens.core.runtime import Harness
from neurolens.read.stats import activation_stats


class _Tok:
    def __call__(self, prompt):
        return {"input_ids": [0, 1, 2]}

    def decode(self, ids):
        return f"t{ids[0]}"


def _fake(x):
    """A stand-in harness whose run() returns a fixed (1, 3, 4) activation."""
    return SimpleNamespace(tok=_Tok(), run=lambda prompt, taps: (None, {t: x for t in taps}))


def test_stats_match_numpy():
    x = torch.tensor([[[1., -2., 3., 0.], [4., 5., -6., 1.], [0., 0., 2., -9.]]])
    s = activation_stats(_fake(x), "p", [(2, "resid_post")], top_k=2, bins=4)
    r, a = s["sites"]["2:resid_post"], x[0].numpy()
    assert s["tokens"] == ["t0", "t1", "t2"]
    assert r["mean"] == pytest.approx(a.mean())
    assert r["std"] == pytest.approx(a.std(ddof=1))
    assert r["min"] == -9 and r["max"] == 5
    assert r["rms"] == pytest.approx(np.sqrt((a ** 2).mean()))
    assert r["token_norm"] == pytest.approx(np.linalg.norm(a, axis=1).tolist())
    assert [d["dim"] for d in r["top_dims"]] == [3, 2]                
    assert sum(r["histogram"]["counts"]) == a.size


def test_positions_and_constant_site():
    x = torch.zeros(1, 3, 4)
    s = activation_stats(_fake(x), "p", [(0, "mlp_out")], positions=[2], bins=4)
    r = s["sites"]["0:mlp_out"]
    assert s["tokens"] == ["t2"] and r["token_norm"] == [0.0]
    assert sum(r["histogram"]["counts"]) == 4                         


def test_real_model_is_json(lm):
    tok, model = lm
    h = Harness(model, tok)
    s = activation_stats(h, "The Eiffel Tower is in", [(0, "embed"), (2, "mlp_out")])
    json.dumps(s)
    assert len(s["sites"]["2:mlp_out"]["token_norm"]) == len(s["tokens"])