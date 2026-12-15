import pytest
import torch
from neurolens.core.runtime import Harness
from neurolens.methods.jlens import fit_jlens, jacobian_sums, kept_positions
from neurolens.methods.jpp import combine, count_weights, fit_experts, fit_routers
from neurolens.methods.lenses import top_tokens
from neurolens.utils.router import fit_router

PROMPTS = ["The capital of India is the city of New Delhi",
           "Water boils at one hundred degrees Celsius at sea level"]
SKIP = 2  

pytestmark = pytest.mark.needs_lrp

def test_kept_positions():
    assert kept_positions(20, 16).tolist() == [16, 17, 18]
    with pytest.raises(ValueError):
        kept_positions(17, 16)


def test_router_clusters_by_direction_not_magnitude():
    g = torch.Generator().manual_seed(0)
    u, v = torch.zeros(16), torch.zeros(16)
    u[0], v[1] = 1.0, 1.0
    scales = torch.rand(40, 1, generator=g) * 100 + 1          
    a = scales[:20] * u + 0.01 * torch.randn(20, 16, generator=g)
    b = scales[20:] * v + 0.01 * torch.randn(20, 16, generator=g)
    r = fit_router(torch.cat([a, b]), n_clusters=2, dim=4)
    lab = r.assign(torch.cat([a, b]))
    assert len(set(lab[:20].tolist())) == 1 and len(set(lab[20:].tolist())) == 1
    assert lab[0] != lab[20]
    assert torch.allclose(r.components.T @ r.components, torch.eye(4), atol=1e-5)


def test_masked_row_matches_explicit_double_sum(lm):
    tok, model = lm
    h = Harness(model, tok)
    layer, k = h.n_layers // 2, 7
    S, _ = jacobian_sums(h, PROMPTS[0], [layer], [k], skip_first=SKIP)

    final, src = (h.n_layers - 1, "resid_post"), (layer, "resid_post")
    _, acts, deltas = h.forward_with_deltas(PROMPTS[0], [final], [src])
    out = acts[final][0]
    keep = kept_positions(out.shape[0], SKIP)
    total = torch.zeros(h.hidden)
    for tp in keep.tolist():
        (g,) = torch.autograd.grad(out[tp, k], [deltas[src]], retain_graph=True)
        total += g[0, keep].sum(0)
    err = (S[layer][0] - total).abs().max()
    assert err <= 1e-4 * total.abs().max()


def test_count_weighted_experts_equal_masked_pooled(lm):
    tok, model = lm
    h = Harness(model, tok)
    layers, rows = [0, h.n_layers // 2], [0, 7, 42]

    pooled = fit_jlens(h, PROMPTS, layers, rows, batch_rows=2, skip_first=SKIP)
    routers = fit_routers(h, PROMPTS, layers, n_clusters=3, dim=8, skip_first=SKIP)
    experts, counts, _ = fit_experts(h, PROMPTS, layers, routers, skip_first=SKIP,
                                         min_positions=0, rows=rows, batch_rows=2, lrp=None)
    mixed = combine(experts, count_weights(counts))

    lengths = [tok(p, return_tensors="pt")["input_ids"].shape[1] for p in PROMPTS]
    kept_total = sum(T - 1 - SKIP for T in lengths)
    for l in layers:
        assert int(counts[l].sum()) == kept_total
        err = (mixed[l] - pooled[l]).abs().max()
        assert err <= 1e-4 * pooled[l].abs().max(), (l, err.item())


def test_small_clusters_fall_back_to_pooled(lm):
    tok, model = lm
    h = Harness(model, tok)
    layer = h.n_layers // 2
    routers = fit_routers(h, PROMPTS, [layer], n_clusters=3, dim=8, skip_first=SKIP)
    experts, _, fb = fit_experts(h, PROMPTS, [layer], routers, skip_first=SKIP,
                                 min_positions=10**6, rows=[0])
    assert bool(fb[layer].all())
    assert (experts[layer] - experts[layer][0]).abs().max() == 0   


class _FakeTok:
    vocab = ["____", "?!", " cat", " dog"]

    def decode(self, i):
        return self.vocab[i]


def test_readout_filter_skips_non_alnum_tokens():
    logits = torch.tensor([[5.0, 4.0, 3.0, 1.0]])         
    plain = [t for t, _ in top_tokens(_FakeTok(), logits, k=2)]
    filtered = [t for t, _ in top_tokens(_FakeTok(), logits, k=2, filter_readout=True)]
    assert plain == ["____", "?!"]
    assert filtered == [" cat", " dog"]