import torch
from interp_harness.core.capture import capture
from tests.conftest import ATOL


def test_capture_matches_hf(lm):
    tok, model = lm
    enc = tok("The capital of France is", return_tensors="pt")
    with torch.no_grad():
        ref = model(**enc, use_cache=False).logits
        ep = capture(model, enc["input_ids"], enc["attention_mask"])
        out = ep.module()(enc["input_ids"], enc["attention_mask"])
    assert (out - ref).abs().max() < ATOL