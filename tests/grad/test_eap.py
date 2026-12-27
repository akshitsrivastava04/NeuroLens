import torch

from neurolens.utils.tokens import first_token
from neurolens.core.runtime import Harness
from neurolens.grad.attribution import logit_diff
from neurolens.grad.eap import edge_attribution_patching, exact_edge_patching

CLEAN = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When Mary and John went to the store, Mary gave a drink to"


def _metric(tok):
    good, bad = (first_token(tok, w) for w in (" Mary", " John"))
    return logit_diff(good, bad)


def test_edge_add_touches_only_that_reader(lm):
    tok, model = lm
    h = Harness(model, tok)
    L = h.n_layers
    stream = (L - 1, "resid_post")
    clean_logits, clean = h.run(CLEAN, taps=[stream])
    d = torch.randn(h.hidden, generator=torch.Generator().manual_seed(0)).to(h.device)
    logits, acts = h.run(CLEAN, taps=[stream], adds={(L, "readout_in"): (d, None)})
    assert torch.equal(acts[stream], clean[stream])          
    assert not torch.allclose(logits, clean_logits)          


def test_eap_matches_finite_difference(lm):
    tok, model = lm
    h = Harness(model, tok)
    metric = _metric(tok)
    scores, S, R = edge_attribution_patching(h, CLEAN, CORRUPT, metric)
    u, v = (0, "embed"), (h.n_layers // 2, "attn_in")
    _, clean = h.run(CLEAN, taps=[u])
    _, corrupt = h.run(CORRUPT, taps=[u])
    eps = 1e-1
    delta = corrupt[u] - clean[u]
    up = float(metric(h.run(CLEAN, adds={v: (eps * delta[0], None)})[0]))
    down = float(metric(h.run(CLEAN, adds={v: (-eps * delta[0], None)})[0]))
    fd = (up - down) / (2 * eps)
    est = scores[S.index(u), R.index(v)].item()
    assert abs(fd - est) < 1e-2 * max(1.0, abs(est)), (fd, est)


def test_eap_ranks_like_exact_on_readout_edges(lm):
    tok, model = lm
    h = Harness(model, tok)
    metric = _metric(tok)
    scores, S, R = edge_attribution_patching(h, CLEAN, CORRUPT, metric)
    v = (h.n_layers, "readout_in")
    edges = [(u, v) for u in S]
    exact = exact_edge_patching(h, CLEAN, CORRUPT, metric, edges)
    est = torch.tensor([scores[S.index(u), R.index(v)].item() for u, _ in edges])
    ref = torch.tensor([exact[e] for e in edges])
    r = torch.corrcoef(torch.stack([est, ref]))[0, 1].item()
    assert r > 0.9, r


def test_non_causal_pairs_are_nan(lm):
    tok, model = lm
    h = Harness(model, tok)
    scores, S, R = edge_attribution_patching(h, CLEAN, CORRUPT, _metric(tok))
    assert torch.isnan(scores[S.index((3, "mlp_out")), R.index((2, "attn_in"))])
    assert torch.isnan(scores[S.index((3, "attn_out")), R.index((3, "attn_in"))])
    assert not torch.isnan(scores[S.index((3, "attn_out")), R.index((3, "mlp_in"))])