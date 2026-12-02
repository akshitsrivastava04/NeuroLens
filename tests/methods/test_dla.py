import torch 

from interp_harness.core.runtime import Harness 
from interp_harness.methods.dla import (COMPONENTS, direct_logit_attribution, logit_diff_attribution, top_components,)

PROMPT = "THe Eiffel Tower is in the city of"

def _tokens(tok):
    return [tok.encode(w, add_special_tokens=False)[0] for w in ("Paris", "London")]

def test_components_sum_to_residual(lm):
    tok, model = lm
    h = Harness(model, tok)
    L = h.n_layers
    comps = [(l, s) for l in range(L) for s in COMPONENTS]
    _, acts = h.run(PROMPT, taps=comps + [(L - 1, "resid_post")])
    ids, _ = h._encode(PROMPT)
    total = model.model.embed_tokens(ids) + sum(acts[k] for k in comps)
    ref = acts[(L - 1, "resid_post")]
    assert (total - ref).abs().max() < 1e-3 * ref.abs().max()


def test_dla_sums_to_logits(lm):
    tok, model = lm
    h = Harness(model, tok)
    tokens = _tokens(tok)
    contrib = direct_logit_attribution(h, PROMPT, tokens)
    assert len(contrib) == 1 + 2 * h.n_layers
    total = sum(contrib.values())
    ids, mask = h._encode(PROMPT)
    ref = model(input_ids=ids, attention_mask=mask).logits[0, -1, tokens]
    assert torch.allclose(total, ref, atol=1e-3)


def test_logit_diff_and_ranking(lm):
    tok, model = lm 
    h = Harness(model, tok)
    attr = logit_diff_attribution(direct_logit_attribution(h, PROMPT,  _tokens(tok)))
    assert sum(attr.values()) > 0
    top = top_components(attr, k=5)
    assert len(top) == 5
    assert abs(top[0][1]) >= abs(top[-1][1])