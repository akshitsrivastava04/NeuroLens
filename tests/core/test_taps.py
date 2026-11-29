import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from interp_harness.core.capture import capture
from interp_harness.core.rewrite import add_taps

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def test_resid_post_taps_match_hf():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    enc = tok("The capital of India is", return_tensors="pt")
    n = model.config.num_hidden_layers

    ep = capture(model, enc["input_ids"], enc["attention_mask"])
    wanted = [(i, "resid_post") for i in range(n - 1)]
    gm = add_taps(ep, n, wanted)

    with torch.no_grad():
        logits, *taps = gm(enc["input_ids"], enc["attention_mask"])
        ref = model(**enc, use_cache=False, output_hidden_states=True)

    assert (logits - ref.logits).abs().max() < 1e-4    
    for (i, _), act in zip(wanted, taps):
        diff = (act - ref.hidden_states[i + 1]).abs().max().item()
        assert diff < 1e-4, (i, diff)
    print("all", len(taps), "taps match HF hidden_states")