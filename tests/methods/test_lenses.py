import torch
from interp_harness.core.runtime import Harness 
from interp_harness.methods.lenses import logit_lens
from tests.conftest import ATOL 

PROMPT = "The capital of India is" 

def test_last_layer_lens_is_model_output(lm):
    tok, model = lm
    h = Harness(model, tok)
    final, per_layer = logit_lens(h, PROMPT)
    assert (per_layer[h.n_layers - 1] - final[:, -1]).abs().max() < ATOL

def test_lens_matches_manual_hf(lm):
    tok, model = lm 
    h = Harness(model, tok)
    _, per_layer = logit_lens(h, PROMPT)

    enc = tok(PROMPT, return_tensors="pt")
    with torch.no_grad():
        hs = model(**enc, use_cache=False, output_hidden_states=True).hidden_states
        for i in range(h.n_layers - 1):
            ref = model.lm_head(model.model.norm(hs[i+1][:, -1]))
            assert (per_layer[i] - ref).abs().max() < ATOL, i 
            