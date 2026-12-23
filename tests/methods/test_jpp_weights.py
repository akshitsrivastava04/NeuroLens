import torch
import pytest 
from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness
from neurolens.methods.jpp_weights import (
    PairTable, ReadoutItem, combine_logits, expert_logits, fit_expert_weights,
    hit_margins, macro_mean, starting_points, transports,
)
from neurolens.methods.lenses import logit_lens

pytestmark = pytest.mark.needs_jpp

def test_linear_trick_matches_real_readout(lm):
    tok, model = lm
    h = Harness(model, tok)
    layer = h.n_layers // 2
    g = torch.Generator().manual_seed(0)
    J = torch.stack([torch.eye(h.hidden),
                     torch.eye(h.hidden) + 0.1 * torch.randn(h.hidden, h.hidden, generator=g)])
    items = [ReadoutItem("The capital of India is", {"x": [0]})]
    T = transports(h, {layer: J}, items)[layer]                   
    w = torch.tensor([0.6, -0.8])

    combined = combine_logits(expert_logits(h, T), w)             
    x = torch.einsum("e,peh->ph", w, T)
    norm = get_adapter(model).module(model, "final_norm")
    rms_eps = (x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon).sqrt()
    real = model.lm_head(norm(x))                                
    err = (combined - real * rms_eps).abs().max()
    assert err <= 1e-4 * combined.abs().max()


def test_margin_rule_matches_rank():
    torch.manual_seed(0)
    logits = torch.randn(3, 50)
    pairs = PairTable(torch.tensor([0, 1, 2]), torch.tensor([[4, 9], [7, 7], [1, 30]]),
                      torch.tensor([0, 0, 0]), 1)
    margin, _ = hit_margins(logits, pairs, k=5)
    for q in range(3):
        best = logits[q, pairs.candidates[q]].max()
        rank = 1 + int((logits[q] > best).sum())
        assert (margin[q] >= 0) == (rank <= 5)


def test_macro_mean_weights_groups_equally():
    pairs = PairTable(torch.tensor([0, 1, 2]), torch.zeros(3, 1, dtype=torch.long),
                      torch.tensor([0, 0, 1]), 2)
    assert abs(macro_mean(torch.tensor([1.0, 0.0, 1.0]), pairs).item() - 0.75) < 1e-6  


def test_starting_points_pick_best_experts():
    L = torch.zeros(1, 3, 10)
    L[0, :, 3] = 1.0      
    L[0, 2, 7] = 5.0      
    pairs = PairTable(torch.tensor([0]), torch.tensor([[7]]), torch.tensor([0]), 1)
    s = starting_points(L, pairs, k=1, top_n=2)
    assert int(s["select_best"].argmax()) == 2 and s["select_best"].sum() == 1
    assert s["uniform"].tolist() == [1.0, 1.0, 1.0]
    assert s["mean_top"].sum() == 2 and s["mean_top"][2] == 1


def test_fit_finds_the_useful_expert(lm):
    tok, model = lm
    h = Harness(model, tok)
    layer = h.n_layers // 2
    items = []
    for p in ["The capital of India is", "Water boils at", "The cat sat on the"]:
        _, ll = logit_lens(h, p, layers=[layer])
        items.append(ReadoutItem(p, {"top": [int(ll[layer][0].argmax())]}))

    g = torch.Generator().manual_seed(0)
    noise = [torch.randn(h.hidden, h.hidden, generator=g) / h.hidden ** 0.5 for _ in range(3)]
    experts = {layer: torch.stack([torch.eye(h.hidden)] + noise)}   

    lw = fit_expert_weights(h, experts, items, k=10, filter_readout=False, steps=60)[layer]
    assert abs(lw.weights.norm().item() - 1) < 1e-5
    assert int(lw.weights.abs().argmax()) == 0
    assert lw.train_pass == 1.0