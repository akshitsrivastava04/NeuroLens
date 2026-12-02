import torch

from interp_harness.core.runtime import Harness
from interp_harness.write.ablate import directional_ablate

PROMPT = "The Eiffel Tower is in the city of"


def _project(x, d):
    d = d / d.norm()
    return x - (x @ d)[..., None] * d


def test_ablated_sites_are_orthogonal(lm):
    tok, model = lm
    h = Harness(model, tok)
    sites = [(l, "resid_post") for l in range(h.n_layers)]
    d = torch.randn(h.hidden, generator=torch.Generator().manual_seed(0)).to(h.device)
    _, acts = directional_ablate(h, PROMPT, d, sites, taps=sites)
    u = d / d.norm()
    for s in sites:
        x = acts[s]
        assert (x @ u).abs().max() < 1e-4 * x.abs().max(), s


def test_single_site_matches_tap_then_patch(lm):
    tok, model = lm
    h = Harness(model, tok)
    site = (h.n_layers // 2, "resid_post")
    _, clean = h.run(PROMPT, taps=[site])
    d = clean[site][0, -1].clone()                              
    ref, _ = h.run(PROMPT, patches={site: (_project(clean[site], d), None)})
    out, _ = directional_ablate(h, PROMPT, d, [site])
    assert torch.allclose(out, ref, atol=1e-3 * ref.abs().max().item())


def test_multi_layer_is_sequential(lm):
    tok, model = lm
    h = Harness(model, tok)
    a, b = (2, "resid_post"), (h.n_layers // 2, "resid_post")
    _, clean = h.run(PROMPT, taps=[a, b])
    d = clean[a][0, -1].clone()
    naive, _ = h.run(PROMPT, patches={s: (_project(clean[s], d), None) for s in (a, b)})
    exact, _ = directional_ablate(h, PROMPT, d, [a, b])
    assert (exact - naive).abs().max() > 1e-2                 


def test_new_direction_no_recompile(lm):
    tok, model = lm
    h = Harness(model, tok)
    sites = [(1, "resid_post"), (3, "resid_post")]
    g = torch.Generator().manual_seed(1)
    directional_ablate(h, PROMPT, torch.randn(h.hidden, generator=g).to(h.device), sites)
    n = len(h._programs)
    with torch._dynamo.config.patch(error_on_recompile=True):
        directional_ablate(h, PROMPT, torch.randn(h.hidden, generator=g).to(h.device), sites)
    assert len(h._programs) == n