import torch

from neurolens.utils.tokens import first_token
from neurolens.core.runtime import Harness
from neurolens.methods.heads import _pattern, head_atp_qk, head_atp, head_atp_graddrop, _attn_params, _pattern, head_atp_qk

CLEAN = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When Mary and John went to the store, Mary gave a drink to"


def _metric(tok):
    t = first_token(tok, " Mary")
    b = first_token(tok, " John")
    return lambda lg: lg[0, -1, t] - lg[0, -1, b]


def test_key_patch_recomputed_attention_is_exact(lm):
    """The QK fix's recomputed z equals the real forward with that head's keys patched."""
    tok, model = lm
    h = Harness(model, tok)
    l, hd = h.n_layers // 2, 0
    with torch.no_grad():
        _, n = h.run(CORRUPT, taps=[(l, "attn_k")])
        _, c = h.run(CLEAN, taps=[(l, s) for s in ("attn_q", "attn_k", "attn_v")])
        T = c[(l, "attn_q")].shape[2]
        _, p = h.run(CLEAN, taps=[(l, "attn_z")],
                     patches={(l, "attn_k"): (n[(l, "attn_k")], h.head_mask(T, [hd]))})
    q, v = c[(l, "attn_q")][0, hd].float(), c[(l, "attn_v")][0, hd].float()
    kn = n[(l, "attn_k")][0, hd].float()
    scale, cap = _attn_params(h, q.shape[-1])
    pred = _pattern(q, kn, scale, cap) @ v
    ref = p[(l, "attn_z")][0, hd].float()
    assert torch.allclose(pred, ref, atol=1e-4 * ref.abs().max().item())


def test_qk_fix_agrees_with_exact_key_patching(lm):
    tok, model = lm
    h = Harness(model, tok)
    metric = _metric(tok)
    l = h.n_layers // 2
    est = head_atp_qk(h, CLEAN, CORRUPT, metric, [l])[(l, "k")]
    with torch.no_grad():
        lg, _ = h.run(CLEAN)
        _, n = h.run(CORRUPT, taps=[(l, "attn_k")])
        base, k_bad = metric(lg).item(), n[(l, "attn_k")]
        T = k_bad.shape[2]
        exact = torch.tensor([
            metric(h.run(CLEAN, patches={(l, "attn_k"): (k_bad, h.head_mask(T, [hd]))})[0]).item() - base
            for hd in range(est.shape[0])])
    r = torch.corrcoef(torch.stack([est.cpu(), exact]))[0, 1]
    assert r > 0.5, f"AtP* (QK fix) vs exact key patching r={r:.2f}"



def test_self_patch_leaves_forward_unchanged(lm):
    tok, model = lm
    h = Harness(model, tok)
    l = h.n_layers // 2
    with torch.no_grad():
        ref, c = h.run(CLEAN, taps=[(l, "attn_out"), (l, "mlp_out")])
        lg, _ = h.run(CLEAN, patches={s: (c[s], None) for s in c})
    assert torch.allclose(lg, ref, atol=1e-5 * ref.abs().max().item())


def test_graddrop_structure(lm):
    """Drops below the head's layer = plain AtP; dropping its own layer = 0."""
    tok, model = lm
    h = Harness(model, tok)
    metric = _metric(tok)
    l = h.n_layers // 2
    per = head_atp_graddrop(h, CLEAN, CORRUPT, metric, [l], per_layer=True)[l]
    plain = head_atp(h, CLEAN, CORRUPT, metric, [l])[l]
    tol = 1e-4 * plain.abs().max().item() + 1e-6
    for d in range(l):
        assert torch.allclose(per[d], plain, atol=tol), f"drop {d}"
    assert per[l].abs().max() <= tol