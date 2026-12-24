import json

import torch

from neurolens.core.runtime import Harness

PROMPT = "The Eiffel Tower is in the city of"


def _all_sites(s):
    out = list(s["embed"]["sites"])
    for layer in s["layers"]:
        out += layer["sites"]
    return out + s["head"]["sites"]


def test_structure_is_json_and_matches_config(lm):
    tok, model = lm
    h = Harness(model, tok)
    s = h.structure()
    json.dumps(s)                                                   
    assert s["n_layers"] == len(s["layers"]) == model.config.num_hidden_layers
    assert s["params"] == sum(p.numel() for p in model.parameters())


def test_every_listed_site_can_be_tapped(lm):
    tok, model = lm
    h = Harness(model, tok)
    s = h.structure()
    sites = _all_sites(s)
    _, acts = h.run(PROMPT, taps=[(x["layer"], x["name"]) for x in sites])
    T = len(tok(PROMPT)["input_ids"])
    for x in sites:
        want = {"head": (1, s["n_heads"], T, s["head_dim"]),
                "neuron": (1, T, s["intermediate_size"])}.get(x["kind"], (1, T, h.hidden))
        assert acts[(x["layer"], x["name"])].shape == want, x


def test_aliases_point_at_the_same_activation(lm):
    tok, model = lm
    h = Harness(model, tok)
    s = h.structure()
    alias = s["layers"][3]["sites"][0]                              
    target = tuple(alias["same_as"])
    _, acts = h.run(PROMPT, taps=[(3, "resid_pre"), target])
    assert torch.equal(acts[(3, "resid_pre")], acts[target])