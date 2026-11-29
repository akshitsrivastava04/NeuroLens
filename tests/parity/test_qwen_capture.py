import torch 
from transformers import AutoModelForCausalLM, AutoTokenizer
from interp_harness.core.capture import capture

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

def test_capture_matches_hf():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    enc = tok("The capital of India is", return_tensors="pt")

    with torch.no_grad():
        ref = model(**enc, use_cache=False).logits
        ep = capture(model, enc["input_ids"], enc["attention_mask"])
        out = ep.module()(enc["input_ids"], enc["attention_mask"])

    diff = (ref - out).abs().max().item()
    print("max abs diff:", diff)
    assert diff < 1e-4
    
