import torch
from neurolens.utils.tokens import first_token
from neurolens.core.runtime import Harness
from neurolens.methods.jlens import jacobian_sums, jlens_decode, jlens_vector, save_jlens, load_jlens
from neurolens.methods.lenses import logit_lens

from tests.conftest import ATOL

PROMPT = "The capital of India is"

def test_jacobian_rows_match_central_difference(lm):
    tok, model = lm
    h = Harness(model, tok)
    layer, rows = h.n_layers // 2, [0, 7, 42]
    S, _ = jacobian_sums(h, PROMPT, [layer], rows)

    torch.manual_seed(0)
    v = torch.randn(h.hidden)
    v /= v.norm()
    eps = 5e-2
    site, final = (layer, "resid_post"), (h.n_layers - 1, "resid_post")
    _, plus = h.run(PROMPT, taps=[final], adds={site: (eps * v, None)})
    _, minus = h.run(PROMPT, taps=[final], adds={site: (-eps * v, None)})
    fd = (plus[final][0].sum(0) - minus[final][0].sum(0)) / (2 * eps)  # (hidden,)

    for r, k in enumerate(rows):
        jv = (S[layer][r] @ v).item()
        assert abs(jv - fd[k].item()) <= 5e-2 * abs(fd[k].item()) + 5e-2, (k, jv, fd[k].item())


def test_identity_J_decode_equals_logit_lens(lm):
    tok, model = lm
    h = Harness(model, tok)
    layers = [0, h.n_layers // 2]
    J = {l: torch.eye(h.hidden) for l in layers}
    j_out = jlens_decode(h, J, PROMPT)
    _, logit = logit_lens(h, PROMPT, layers=layers)
    for l in layers:
        assert (j_out[l] - logit[l]).abs().max() < ATOL


def test_identity_J_vector_is_unembedding_direction(lm):
    tok, model = lm
    h = Harness(model, tok)
    token = first_token(tok, " New")
    v = jlens_vector(h, torch.eye(h.hidden), token)
    u = model.lm_head.weight[token]
    assert abs(v.norm().item() - 1) < 1e-5
    assert (v - u / u.norm()).abs().max() < 1e-5

def test_save_load_roundtrip(tmp_path):
    J = {0: torch.randn(8, 8), 5: torch.randn(8, 8)}
    path = tmp_path / "j.safetensors"
    save_jlens(J, path, meta={"model": "test", "n_prompts": 2})
    back = load_jlens(path)
    assert set(back) == {0, 5}
    for l in J:
        assert torch.equal(back[l], J[l])

def test_batched_rows_match_single_rows(lm):
    tok, model = lm
    h = Harness(model, tok)
    layers = [0, h.n_layers // 2]
    rows = [0, 7, 42, 100]
    single, n1 = jacobian_sums(h, PROMPT, layers, rows, batch_rows=1)
    batched, n2 = jacobian_sums(h, PROMPT, layers, rows, batch_rows=3) 
    assert n1 == n2
    for l in layers:
        err = (batched[l] - single[l]).abs().max()
        scale = single[l].abs().max()
        print(f"layer {l}: max err {err.item():.2e}, scale {scale.item():.2e}")
        assert err <= 1e-4 * scale, (l, err.item(), scale.item())