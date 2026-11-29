import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from interp_harness.core.capture import capture
from interp_harness.core.sites import find_sites

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

def test_find_sites_shapes():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    enc = tok("The capital of India is", return_tensors="pt")
    ep = capture(model, enc["input_ids"], enc["attention_mask"])

    cfg = model.config
    sites = find_sites(ep.graph, n_layers=cfg.num_hidden_layers)
    expected = (1, enc["input_ids"].shape[1], cfg.hidden_size)

    for (layer, name), node in sites.items():
        shape = tuple(node.meta["val"].shape)
        if layer in (0, cfg.num_hidden_layers - 1):
            print(f"layer {layer} {name} node {node.name} shape: {shape}")
        assert shape == expected, (layer, name, shape)