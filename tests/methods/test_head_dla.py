from tests.conftest import uncap
import torch

from neurolens.core.runtime import Harness
from neurolens.methods.heads import _logit_dir, head_dla

PROMPT = "The Eiffel Tower is in the city of"


def _ids(tok):
    t = tok.encode(" Paris", add_special_tokens=False)[0]
    b = tok.encode(" London", add_special_tokens=False)[0]
    return t, b


def test_heads_sum_to_attn_out_dla(lm):
    tok, model = lm
    h = Harness(model, tok)
    t, b = _ids(tok)
    l = h.n_layers // 2
    per_head = head_dla(h, PROMPT, t, b, [l])[l]
    _, acts = h.run(PROMPT, taps=[(l, "attn_out"), (h.n_layers - 1, "resid_post")])
    d = _logit_dir(h, acts, t, b, -1)
    proj = h.model.get_submodule(f"{h.adapter.layers}.{l}.{h.adapter.attn}.{h.adapter.attn_o}")
    bias = proj.bias.float() @ d if proj.bias is not None else 0.0
    ref = acts[(l, "attn_out")][0, -1].float() @ d
    assert torch.allclose(per_head.sum() + bias, ref, atol=1e-3 * ref.abs().clamp(min=1).item())


def test_components_sum_to_hf_logit_diff(lm):
    """Independent reference: stock HF logits."""
    tok, model = lm
    h = Harness(model, tok)
    t, b = _ids(tok)
    L = h.n_layers
    taps = [(0, "embed")] + [(l, s) for l in range(L) for s in ("attn_out", "mlp_out")]
    taps.append((L - 1, "resid_post"))
    _, acts = h.run(PROMPT, taps=taps)
    d = _logit_dir(h, acts, t, b, -1)
    total = sum(acts[k][0, -1].float() @ d for k in taps[:-1])
    a = h.adapter

    if a.pos_embed:
        ids, _ = h._encode(PROMPT)
        total = total + a.module(model, "pos_embed")(torch.arange(ids.shape[1]))[-1].float() @ d
    
    norm = a.module(model, "final_norm")
    if getattr(norm, "bias", None) is not None:
        W_U = a.module(model, "unembed").weight.float()
        total = total + (W_U[t] - W_U[b]) @ norm.bias.float()

    ids, mask = h._encode(PROMPT)
    logits = uncap(model, model(input_ids=ids, attention_mask=mask, use_cache=False).logits)[0, -1].float()
    ref = logits[t] - logits[b]
    assert torch.allclose(total, ref, atol=1e-2 * ref.abs().clamp(min=1).item())