from tests.conftest import softcap
import torch
from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness 
from neurolens.methods.lenses import logit_lens
from tests.conftest import ATOL 

PROMPT = "The capital of India is" 

def test_last_layer_lens_is_model_output(lm):
    tok, model = lm
    h = Harness(model, tok)
    final, per_layer = logit_lens(h, PROMPT)
    ref = final[:, -1]
    assert (per_layer[h.n_layers - 1] - ref).abs().max() < ATOL * ref.abs().max().clamp(min=1)

def test_lens_matches_manual_hf(lm):
    tok, model = lm 
    h = Harness(model, tok)
    _, per_layer = logit_lens(h, PROMPT)

    enc = tok(PROMPT, return_tensors="pt")
    with torch.no_grad():
        hs = model(**enc, use_cache=False, output_hidden_states=True).hidden_states
        for i in range(h.n_layers - 1):
            ref = softcap(model, model.lm_head(get_adapter(model).module(model, "final_norm")(hs[i+1][:, -1])))
            assert (per_layer[i] - ref).abs().max() < ATOL, i 
            