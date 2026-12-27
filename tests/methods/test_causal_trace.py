import torch

from neurolens.utils.tokens import first_token
from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness
from neurolens.methods.causal_trace import causal_trace, subject_positions

PROMPT = "The Eiffel Tower is in the city of"


def test_subject_positions(lm):
    tok, _ = lm
    pos = subject_positions(tok, PROMPT, "Eiffel Tower")
    ids = tok(PROMPT)["input_ids"]
    text = tok.decode([ids[i] for i in pos])
    assert "Eiffel" in text and "Tower" in text


def test_embed_site_is_embedding(lm):
    tok, model = lm
    h = Harness(model, tok)
    _, acts = h.run(PROMPT, taps=[(0, "embed")])
    ids, _ = h._encode(PROMPT)
    assert torch.allclose(acts[(0, "embed")], get_adapter(model).module(model, "embed")(ids), atol=1e-5)


def test_trace_restores_exactly_at_final_state(lm):
    tok, model = lm
    h = Harness(model, tok)
    L = h.n_layers
    answer = first_token(tok, " Paris")
    r = causal_trace(h, PROMPT, "Eiffel Tower", answer, sites=("resid_post",),
                     layers=[0, L - 1], n_samples=2)
    assert r["p_corrupt"] != r["p_clean"] 
    grid = r["effects"]["resid_post"]
    assert abs(grid[1, -1].item() - (r["p_clean"] - r["p_corrupt"])) < 1e-4
    assert abs(grid[0, 0].item()) < 1e-4