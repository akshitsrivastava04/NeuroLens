import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from interp_harness.core.capture import capture
from interp_harness.core.rewrite import rewrite

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def test_full_resid_swap_gives_clean_logits():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    clean = tok("The capital of India is", return_tensors="pt")
    corrupt = tok("The capital of Spain is", return_tensors="pt")
    assert clean["input_ids"].shape == corrupt["input_ids"].shape, "prompts must tokenize to same length"

    seq, hidden = clean["input_ids"].shape[1], model.config.hidden_size
    site = (10, "resid_post")
    ep = capture(model, clean["input_ids"], clean["attention_mask"])
    gm = rewrite(ep, model.config.num_hidden_layers, taps=[site], patches=[site])

    dummy = torch.zeros(1, seq, hidden)
    off = torch.zeros(1, seq, 1, dtype=torch.bool)
    on = torch.ones(1, seq, 1, dtype=torch.bool)

    with torch.no_grad():
        clean_logits, clean_act = gm(clean["input_ids"], clean["attention_mask"], dummy, off)
        corrupt_logits, _ = gm(corrupt["input_ids"], corrupt["attention_mask"], dummy, off)
        patched_logits, _ = gm(corrupt["input_ids"], corrupt["attention_mask"], clean_act, on)
        hf_clean = model(**clean, use_cache=False).logits

    assert (clean_logits - hf_clean).abs().max() < 1e-4          
    assert (corrupt_logits - clean_logits).abs().max() > 1e-2    
    assert (patched_logits - clean_logits).abs().max() < 1e-4    
    print("full-swap patch reproduces clean logits")