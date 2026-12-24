import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neurolens.adapters import get_adapter
from neurolens.core.capture import capture
from neurolens.core.sites import find_sites

def test_find_sites_shapes(lm):
    tok, model = lm
    enc = tok("The capital of India is", return_tensors="pt")
    ep = capture(model, enc["input_ids"], enc["attention_mask"])
    cfg = model.config
    sites = find_sites(ep.graph, cfg.num_hidden_layers, get_adapter(model))
    expected = (1, enc["input_ids"].shape[1], cfg.hidden_size)
    T, H = enc["input_ids"].shape[1], cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    for (layer, name), node in sites.items():
        shape = tuple(node.meta["val"].shape)
        if name in ("attn_q", "attn_k", "attn_v", "attn_z"):
            assert shape[0] == 1 and shape[1] == H and shape[3] == head_dim, (layer, name, shape)
        elif name == "mlp_act":
            assert shape == (1, T, get_adapter(model).neuron_weights(model, layer)[0].shape[1]), (layer, name, shape)
        else:
            assert shape[0] == 1 and shape[2] == cfg.hidden_size, (layer, name, shape)