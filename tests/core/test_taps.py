import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neurolens.adapters import get_adapter
from neurolens.core.capture import capture
from neurolens.core.rewrite import add_taps
from tests.conftest import ATOL



def test_resid_post_taps_match_hf(lm):
    tok, model = lm
    enc = tok("The capital of India is", return_tensors="pt")
    n = model.config.num_hidden_layers
    ep = capture(model, enc["input_ids"], enc["attention_mask"])
    wanted = [(i, "resid_post") for i in range(n - 1)]
    gm = add_taps(ep, n, wanted, adapter=get_adapter(model))
    with torch.no_grad():
        logits, *taps = gm(enc["input_ids"], enc["attention_mask"])
        ref = model(**enc, use_cache=False, output_hidden_states=True)
    assert (logits - ref.logits).abs().max() < ATOL
    for (i, _), act in zip(wanted, taps):
        assert (act - ref.hidden_states[i + 1]).abs().max() < ATOL, i