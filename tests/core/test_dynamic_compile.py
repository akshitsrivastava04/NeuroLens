import torch 
from neurolens.adapters import get_adapter
from neurolens.core.capture import capture
from neurolens.core.rewrite import rewrite
from tests.conftest import ATOL

COMPILE_ATOL = 1e-3

def test_one_graph_many_lengths(lm):
    tok, model = lm
    short = tok("The capital of India is", return_tensors="pt")
    long = tok("After a long day of travel, we learned that the capital of India is", return_tensors="pt")
    n = model.config.num_hidden_layers
    site = (n // 2, "resid_post")

    ep = capture(model, short["input_ids"], short["attention_mask"], dynamic_seq=True)
    gm = rewrite(ep, n, taps=[site], adapter=get_adapter(model))

    with torch.no_grad():
        for enc in (short, long):
            logits, act = gm(enc["input_ids"], enc["attention_mask"])
            ref = model(**enc, use_cache=False, output_hidden_states=True)
            assert (logits - ref.logits).abs().max() < ATOL
            assert (act - ref.hidden_states[n // 2 + 1]).abs().max() < ATOL


def test_compiled_patching_without_recompile(lm):
    tok, model = lm
    enc = tok("The capital of India is", return_tensors="pt")
    ids, mask = enc["input_ids"], enc["attention_mask"]
    n, hidden, seq = model.config.num_hidden_layers, model.config.hidden_size, ids.shape[1]
    site = (n // 2, "resid_post")

    gm = rewrite(capture(model, ids, mask), n, taps=[site], patches=[site], adapter=get_adapter(model))
    off = torch.zeros(1, seq, 1, dtype=torch.bool)
    on = ~off
    zeros = torch.zeros(1, seq, hidden)

    torch._dynamo.reset()
    compiled = torch.compile(gm, fullgraph=True)

    with torch.no_grad():
        e_log, act = gm(ids, mask, zeros, off)
        c_log, _ = compiled(ids, mask, zeros, off)
        assert (c_log - e_log).abs().max() < COMPILE_ATOL 

        with torch._dynamo.config.patch(error_on_recompile=True):
            e_patch, _ = gm(ids, mask, act * 0.5, on)
            c_patch, _ = compiled(ids, mask, act * 0.5, on)

    assert (e_patch - e_log).abs().max() > 1e-2 
    assert (c_patch - e_patch).abs().max() < COMPILE_ATOL