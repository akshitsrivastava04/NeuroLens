import torch

from neurolens.core.runtime import Harness
from neurolens.methods.heads import attention_pattern, head_out

PROMPT = "The Eiffel Tower is in the city of"
CLEAN = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When Mary and John went to the store, Mary gave a drink to"


def test_heads_sum_to_attn_out(lm):
    tok, model = lm
    h = Harness(model, tok)
    l = h.n_layers // 2
    outs, bias = head_out(h, PROMPT, [l])
    _, acts = h.run(PROMPT, taps=[(l, "attn_out")])
    ref = acts[(l, "attn_out")][0]
    assert torch.allclose(outs[l].sum(0) + bias[l], ref, atol=1e-4 * ref.abs().max().item())


def test_pattern_matches_hf_eager_attention(lm):
    tok, model = lm
    h = Harness(model, tok)
    l = h.n_layers // 2
    ours = attention_pattern(h, PROMPT, [l])[l]
    ids, mask = h._encode(PROMPT)
    orig = model.config._attn_implementation
    model.set_attn_implementation("eager")
    try:
        ref = model(input_ids=ids, attention_mask=mask, output_attentions=True,
                    use_cache=False).attentions[l][0]
    finally:
        model.set_attn_implementation(orig)
    assert torch.allclose(ours, ref, atol=1e-4)


def test_per_head_patch_matches_reference(lm):
    """Gate: patching one head through attn_z equals replacing that head's slice of
    o_proj's input in HF's own forward (a test-only reference hook)."""
    tok, model = lm
    h = Harness(model, tok)
    l, hd = h.n_layers // 2, 0
    _, corrupt = h.run(CORRUPT, taps=[(l, "attn_z")])
    z_bad = corrupt[(l, "attn_z")]                             
    T, D = z_bad.shape[2], z_bad.shape[3]

    ours, _ = h.run(CLEAN, patches={(l, "attn_z"): (z_bad, h.head_mask(T, [hd]))})

    def swap_head(_m, args):
        x = args[0].clone()                                    
        x[..., hd * D:(hd + 1) * D] = z_bad[0, hd]
        return (x,) + args[1:]

    a = h.adapter
    o_proj = h.model.get_submodule(f"{a.layers}.{l}.{a.attn}.{a.attn_o}")
    handle = o_proj.register_forward_pre_hook(swap_head)
    try:
        ids, mask = h._encode(CLEAN)
        ref = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    finally:
        handle.remove()
    clean, _ = h.run(CLEAN)
    assert torch.allclose(ours, ref, atol=1e-4 * ref.abs().max().item())
    assert not torch.allclose(ours, clean)                      