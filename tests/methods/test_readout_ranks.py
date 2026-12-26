import pytest 
import torch 

from neurolens.core.runtime import Harness
from neurolens.methods.jpp_weights import ReadoutItem
from neurolens.methods.lenses import logit_lens
from neurolens.methods.readout_eval import best_ranks, bootstrap, readout_filter, readout_pass_any

@pytest.mark.needs_jpp 
def test_best_ranks_match_the_sorted_logit_lens(lm):
    """With identity Jacobians the lens is the logit lens; count ranks there by sorting."""
    tok, model = lm
    h = Harness(model, tok)
    layers = [1, h.n_layers // 2, h.n_layers - 2]
    items = [ReadoutItem("The capital of India is", {"a": [100, 200], "b": [300]}, "x"),
             ReadoutItem("Water boils at", {"c": [50]}, "y")]
    lens = {l: torch.eye(h.hidden, device=h.device) for l in layers}
    excluded = readout_filter(h, items)
    got = best_ranks(h, lens, items, excluded)
    for it, ranks in zip(items, got):
        _, ll = logit_lens(h, it.prompt, layers=layers)
        for ids, r in zip(it.intermediates.values(), ranks):
            ref = []
            for l in layers:
                order = [t for t in ll[l][0].argsort(descending=True).tolist() if not excluded[t]]
                ref += [order.index(i) + 1 for i in ids]
            assert abs(r - min(ref)) <= max(1, 0.001 * min(ref))
    for k in (10, 1000):
        by_task = [sum(r <= k for r in ranks) / len(ranks) for ranks in got]
        assert readout_pass_any(h, lens, items, k=k) == pytest.approx(sum(by_task) / 2)


def test_bootstrap_matches_the_standard_error():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(400, generator=g) + 1.0, 3 * torch.randn(100, generator=g)
    r = bootstrap(torch.cat([a, b]).tolist(), ["a"] * 400 + ["b"] * 100)
    for name, v in (("a", a), ("b", b)):
        mean, low, high = r[name]
        assert mean == pytest.approx(v.mean().item(), abs=1e-6)
        assert (high - low) / 2 == pytest.approx(1.96 * v.std().item() / len(v) ** 0.5, rel=0.08)
    assert r["ALL"][0] == pytest.approx((a.mean() + b.mean()).item() / 2, abs=1e-6)
    assert r["a"][1] > 0


def test_bootstrap_keeps_groups_apart():
    """Constant values per group: resampling inside groups has no spread at all."""
    r = bootstrap([1.0] * 5 + [0.0] * 50, ["a"] * 5 + ["b"] * 50)
    assert r["a"] == (1.0, 1.0, 1.0) and r["b"] == (0.0, 0.0, 0.0) and r["ALL"] == (0.5, 0.5, 0.5)