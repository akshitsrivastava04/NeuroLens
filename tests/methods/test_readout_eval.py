import json
import torch 
import pytest 
from neurolens.utils.tokens import first_token
from neurolens.core.runtime import Harness
from neurolens.methods.jpp_weights import ReadoutItem
from neurolens.methods.lenses import logit_lens
from neurolens.methods.readout_eval import readout_pass
from neurolens.methods.readout_eval import load_jlens_evals, readout_pass_any

pytestmark = pytest.mark.needs_jpp

def test_loader_positions(lm, tmp_path):
    tok, _ = lm
    data = {
        "lens-eval-multihop.json": {"items": [{"name": "a", "prompt": "Fact: The capital of France is ",
                                               "target": "Paris", "intermediates": ["France"]}]},
        "lens-eval-poetry.json": {"items": [{"name": "b", "prompt": "Roses are red,\nViolets",
                                             "intermediates": ["blue"]}]},
        "lens-eval-typo.json": {"items": [{"name": "c", "prompt": "She walked accross",
                                           "intermediates": ["across"]}]},
    }
    for name, d in data.items():
        (tmp_path / name).write_text(json.dumps(d))
    items, _ = load_jlens_evals(tmp_path, tok)
    by = {it.group: it for it in items}

    mh = by["multihop"]
    ids = tok(mh.prompt)["input_ids"]
    assert "Paris" in tok.decode(ids[mh.position + 1])       
    assert mh.answer_id == ids[mh.position + 1]

    po = by["poetry"]
    assert "\n" in tok.decode(tok(po.prompt)["input_ids"][po.position])

    ty = by["typo"]
    assert ty.position == len(tok(ty.prompt)["input_ids"]) - 1

def test_identity_lens_scores_like_logit_lens(lm):
    tok, model =lm 
    h = Harness(model, tok)
    layer = h.n_layers // 2
    prompts = ["The capital of India is", "Water boils at", "The cat sat on the"]
    items, expected = [], []
    for i, p in enumerate(prompts):
        _, ll = logit_lens(h, p, layers=[layer])
        ranked = ll[layer][0].argsort(descending=True)
        tid = int(ranked[0] if i < 2 else ranked[50])    
        items.append(ReadoutItem(p, {"x": [tid]}))
        expected.append(1.0 if i < 2 else 0.0)

    score = readout_pass(h, {layer: torch.eye(h.hidden)}, items, k=10, filter_readout=False)
    assert abs(score[layer] - sum(expected) / len(expected)) < 1e-6

    import json

from neurolens.methods.readout_eval import load_jlens_evals, readout_pass_any


def test_loader_positions(lm, tmp_path):
    tok, _ = lm
    data = {
        "lens-eval-multihop.json": {"items": [{"name": "a", "prompt": "Fact: The capital of France is ",
                                               "target": "Paris", "intermediates": ["France"]}]},
        "lens-eval-poetry.json": {"items": [{"name": "b", "prompt": "Roses are red,\nViolets",
                                             "intermediates": ["blue"]}]},
        "lens-eval-typo.json": {"items": [{"name": "c", "prompt": "She walked accross",
                                           "intermediates": ["across"]}]},
    }
    for name, d in data.items():
        (tmp_path / name).write_text(json.dumps(d))
    items, _ = load_jlens_evals(tmp_path, tok)
    by = {it.group: it for it in items}

    mh = by["multihop"]
    ids = tok(mh.prompt)["input_ids"]
    assert "Paris" in tok.decode(ids[mh.position + 1])        
    assert mh.answer_id == ids[mh.position + 1]

    po = by["poetry"]
    assert "\n" in tok.decode(tok(po.prompt)["input_ids"][po.position])

    ty = by["typo"]
    assert ty.position == len(tok(ty.prompt)["input_ids"]) - 1


def test_any_layer_is_at_least_best_single_layer(lm):
    tok, model = lm
    h = Harness(model, tok)
    layers = [h.n_layers // 3, 2 * h.n_layers // 3]
    items = [ReadoutItem("The capital of India is", {"x": [first_token(tok, " New")]})]
    lens = {l: torch.eye(h.hidden) for l in layers}
    per_layer = readout_pass(h, lens, items, k=10, filter_readout=False)
    assert readout_pass_any(h, lens, items, k=10, filter_readout=False) >= max(per_layer.values())