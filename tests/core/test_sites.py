import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from interp_harness.core.capture import capture
from interp_harness.core.sites import find_sites

def test_find_sites_shapes(lm):
    tok, model = lm
    enc = tok("The capital of India is", return_tensors="pt")
    ep = capture(model, enc["input_ids"], enc["attention_mask"])
    cfg = model.config
    sites = find_sites(ep.graph, cfg.num_hidden_layers)
    expected = (1, enc["input_ids"].shape[1], cfg.hidden_size)
    for (layer, name), node in sites.items():
        shape = node.meta["val"].shape
        assert shape[0] == 1 and shape[2] == cfg.hidden_size, (layer, name, shape)