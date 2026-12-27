import torch

from neurolens.utils.tokens import first_token
from neurolens.core.runtime import Harness
from neurolens.methods.heads import head_atp

CLEAN = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When Mary and John went to the store, Mary gave a drink to"


def _metric(tok):
    t = first_token(tok, " Mary")
    b = first_token(tok, " John")
    return lambda lg: lg[0, -1, t] - lg[0, -1, b]


def _patched(h, metric, l, z, hd, T):
    with torch.no_grad():
        lg, _ = h.run(CLEAN, patches={(l, "attn_z"): (z, h.head_mask(T, [hd]))})
    return metric(lg).item()


def test_atp_matches_finite_difference(lm):
    """Exact check of the gradient term: d/de metric(z_clean + e * dz_head) at e=0."""
    tok, model = lm
    h = Harness(model, tok)
    metric = _metric(tok)
    l = h.n_layers // 2
    scores = head_atp(h, CLEAN, CORRUPT, metric, [l])[l]
    hd = scores.abs().argmax().item()
    with torch.no_grad():
        _, c = h.run(CLEAN, taps=[(l, "attn_z")])
        _, k = h.run(CORRUPT, taps=[(l, "attn_z")])
    z0, dz = c[(l, "attn_z")], k[(l, "attn_z")] - c[(l, "attn_z")]
    T, eps = z0.shape[2], 1e-2
    fd = (_patched(h, metric, l, z0 + eps * dz, hd, T)
          - _patched(h, metric, l, z0 - eps * dz, hd, T)) / (2 * eps)
    s = scores[hd].item()
    assert abs(fd - s) <= 0.05 * abs(s) + 1e-3


def test_atp_agrees_with_exact_patching(lm):
    """AtP is an approximation: it should rank heads like exact patching does."""
    tok, model = lm
    h = Harness(model, tok)
    metric = _metric(tok)
    l = h.n_layers // 2
    scores = head_atp(h, CLEAN, CORRUPT, metric, [l])[l]
    with torch.no_grad():
        lg, _ = h.run(CLEAN)
        _, k = h.run(CORRUPT, taps=[(l, "attn_z")])
    base, z_bad = metric(lg).item(), k[(l, "attn_z")]
    T = z_bad.shape[2]
    exact = torch.tensor([_patched(h, metric, l, z_bad, hd, T) - base
                          for hd in range(scores.shape[0])])
    r = torch.corrcoef(torch.stack([scores.cpu(), exact]))[0, 1]
    assert r > 0.5, f"AtP vs exact correlation {r:.2f}"