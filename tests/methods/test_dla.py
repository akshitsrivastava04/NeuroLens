from tests.conftest import uncap
import torch

from neurolens.utils.tokens import first_token
from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness
from neurolens.methods.dla import (COMPONENTS, direct_logit_attribution, logit_diff_attribution, top_components,)

PROMPT = "The Eiffel Tower is in the city of"


def _tokens(tok):
    return [first_token(tok, w) for w in (" Paris", " London")]


def test_components_sum_to_residual(lm):
    tok, model = lm
    h = Harness(model, tok)
    L = h.n_layers
    comps = [(l, s) for l in range(L) for s in COMPONENTS]
    _, acts = h.run(PROMPT, taps=comps + [(L - 1, "resid_post")])
    ids, _ = h._encode(PROMPT)
    a = get_adapter(model)
    total = a.module(model, "embed")(ids) + sum(acts[k] for k in comps)
    for v in a.stream_inputs(model, ids).values():
        total = total + v
    ref = acts[(L - 1, "resid_post")]
    assert (total - ref).abs().max() < 1e-3 * ref.abs().max()


def test_dla_sums_to_logits(lm):
    tok, model = lm
    h = Harness(model, tok)
    tokens = _tokens(tok)
    contrib = direct_logit_attribution(h, PROMPT, tokens)
    a = h.adapter
    ids, mask = h._encode(PROMPT)
    norm_bias = getattr(a.module(model, "final_norm"), "bias", None) is not None
    extra = len(a.stream_inputs(model, ids)) + norm_bias
    assert len(contrib) == 1 + 2 * h.n_layers + extra
    total = sum(contrib.values())
    ids, mask = h._encode(PROMPT)
    ref = uncap(model, model(input_ids=ids, attention_mask=mask).logits)[0, -1, tokens].float()
    assert torch.allclose(total, ref, atol=1e-3 * ref.abs().max().clamp(min=1).item())


def test_logit_diff_and_ranking(lm):
    tok, model = lm
    h = Harness(model, tok)
    tokens = _tokens(tok)
    attr = logit_diff_attribution(direct_logit_attribution(h, PROMPT, tokens))
    ids, mask = h._encode(PROMPT)
    lg = uncap(model, model(input_ids=ids, attention_mask=mask).logits)[0, -1]
    ref = (lg[tokens[0]] - lg[tokens[1]]).item()
    assert abs(sum(attr.values()) - ref) < 1e-3 * max(1.0, abs(ref))
    top = top_components(attr, k=5)
    assert len(top) == 5
    assert abs(top[0][1]) >= abs(top[-1][1])