import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neurolens.adapters import get_adapter
from neurolens.core.capture import capture
from neurolens.core.rewrite import rewrite
from tests.conftest import ATOL
def test_full_resid_swap_gives_clean_logits(lm):
    tok, model = lm
    clean = tok("The capital of India is", return_tensors="pt")
    corrupt = tok("The capital of Spain is", return_tensors="pt")
    assert clean["input_ids"].shape == corrupt["input_ids"].shape

    n, hidden = model.config.num_hidden_layers, model.config.hidden_size
    seq = clean["input_ids"].shape[1]
    site = (n // 2, "resid_post")
    ep = capture(model, clean["input_ids"], clean["attention_mask"])
    gm = rewrite(ep, n, taps=[site], patches=[site], adapter=get_adapter(model))

    dummy = torch.zeros(1, seq, hidden)
    off = torch.zeros(1, seq, 1, dtype=torch.bool)
    on = ~off
    with torch.no_grad():
        c_log, c_act = gm(clean["input_ids"], clean["attention_mask"], dummy, off)
        x_log, _ = gm(corrupt["input_ids"], corrupt["attention_mask"], dummy, off)
        p_log, _ = gm(corrupt["input_ids"], corrupt["attention_mask"], c_act, on)
        hf = model(**clean, use_cache=False).logits

    assert (c_log - hf).abs().max() < ATOL
    assert (x_log - c_log).abs().max() > 1e-2
    assert (p_log - c_log).abs().max() < ATOL