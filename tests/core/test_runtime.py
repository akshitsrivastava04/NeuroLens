from neurolens.core.runtime import Harness 
from tests.conftest import ATOL

def test_run_taps_match_hf(lm):
    tok, model = lm 
    h = Harness(model, tok)
    n = h.n_layers
    taps = [(i, "resid_post") for i in range(n-1)]
    logits, acts = h.run("The capital of India is", taps=taps)

    enc = tok("The capital of India is", return_tensors="pt")
    ref = model(**enc, use_cache=False, output_hidden_states=True)
    assert (logits - ref.logits).abs().max() < ATOL 
    for (i, _), act in acts.items():
        assert (act - ref.hidden_states[i+1]).abs().max() < ATOL 

def test_last_position_patch_respects_casuality(lm):
    tok, model = lm 
    h = Harness(model, tok)
    site = (h.n_layers // 2, "resid_post")

    _, clean = h.run("The capital of India is", taps=[site])
    corrupt_logits, _ = h.run("The capital of Spain is")
    patched_logits, _ = h.run(
        "The capital of Spain is", patches = {site: (clean[site], [-1])}
    )

    earlier = slice(0, -1)
    assert (patched_logits[:, earlier] - corrupt_logits[:, earlier]).abs().max() < ATOL 
    assert (patched_logits[:, -1] - corrupt_logits[:, -1]).abs().max() > 1e-2

def test_program_cache_reuses_graphs(lm):
    tok, model = lm
    h = Harness(model, tok)
    site = (1, "resid_post")
    n = len(h._programs)
    for prompt in ["a b c", "The cat sat on the couch", "hello"]:
        h.run(prompt, taps=[site])
    assert len(h._programs) == n + 1