import types

import pytest
import torch

from neurolens.utils.tokens import first_token
from neurolens.core.capture import capture
from neurolens.core.lrp import RLENS, LrpRules, find_lrp_nodes
from neurolens.core.runtime import Harness
from neurolens.adapters import get_adapter

PROMPT = "The capital of India is"
pytestmark = pytest.mark.needs_lrp


def _patch_reference(model, rules):
    """Reference LRP by swapping module forwards (jpp_lens style). Test-only."""
    a = get_adapter(model)

    def rms_fwd(self, x):
        dtype = x.dtype
        x32 = x.to(torch.float32)
        scale = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * (x32 * (scale.detach() if rules.ln else scale)).to(dtype)

    def ln_fwd(self, x):
        std = (x.var(-1, unbiased=False, keepdim=True) + self.eps).sqrt()
        return (x - x.mean(-1, keepdim=True)) / (std.detach() if rules.ln else std) * self.weight + self.bias

    def gated_mlp_fwd(self, x):
        z = self.gate_proj(x)
        act = z * torch.sigmoid(z).detach() if rules.identity else self.act_fn(z)
        p = act * self.up_proj(x)
        if rules.half:
            p = 0.5 * p + 0.5 * p.detach()
        return self.down_proj(p)

    def gelu_mlp_fwd(self, x):
        z = self.c_fc(x)
        y = self.act(z)
        if rules.identity:
            y = z * (y / z).detach()
        return self.c_proj(y)

    layernorm = a.norm == "layernorm"
    norm_fwd, mlp_fwd = (ln_fwd, gelu_mlp_fwd) if layernorm else (rms_fwd, gated_mlp_fwd)
    layers = a.module(model, "layers")
    norms = [a.module(model, "final_norm")]
    for layer in layers:
        norms += [getattr(layer, a.attn_norm), getattr(layer, a.mlp_norm)]
    mlps = [getattr(layer, a.mlp) for layer in layers]
    for m in norms:
        m.forward = types.MethodType(norm_fwd, m)
    for m in mlps:
        m.forward = types.MethodType(mlp_fwd, m)
    return norms + mlps


def _restore(patched):
    for m in patched:
        m.__dict__.pop("forward", None)     


def test_finds_expected_nodes(lm):
    tok, model = lm
    enc = tok(PROMPT, return_tensors="pt")
    nodes = find_lrp_nodes(capture(model, enc["input_ids"], enc["attention_mask"]).module().graph, get_adapter(model))
    n = model.config.num_hidden_layers
    assert len(nodes["ln"]) == 2 * n + 1        
    gated = get_adapter(model).norm == "rms"
    assert len(nodes["act"]) == n and len(nodes["gate_mul"]) == (n if gated else 0)


@pytest.mark.parametrize("rules", [
    LrpRules(ln=True, identity=False, half=False),
    LrpRules(ln=False, identity=True, half=False),
    LrpRules(ln=False, identity=False, half=True),
    RLENS,
], ids=["ln", "identity", "half", "all"])
def test_lrp_grads_match_patched_reference(lm, rules):
    tok, model = lm
    h = Harness(model, tok)
    n = h.n_layers
    sites = [(0, "resid_post"), (n // 2, "resid_post")]
    target = first_token(tok, " New")
    metric = lambda logits: logits[0, -1, target]

    value, _, grads = h.run_with_grad(PROMPT, sites, metric, lrp=rules)   

    enc = tok(PROMPT, return_tensors="pt")
    patched = _patch_reference(model, rules)
    try:
        embeds = model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
        out = model(inputs_embeds=embeds, attention_mask=enc["attention_mask"],
                    use_cache=False, output_hidden_states=True)
        ref_value = out.logits[0, -1, target]
        refs = torch.autograd.grad(ref_value, [out.hidden_states[i + 1] for i, _ in sites])
    finally:
        _restore(patched)                               

    assert abs(value.item() - ref_value.item()) <= 1e-3 * abs(ref_value.item()) + 1e-4
    for s, ref in zip(sites, refs):
        err = (grads[s] - ref).abs().max()
        assert err <= 1e-3 * ref.abs().max() + 1e-6, (s, err.item())


def test_lrp_keeps_forward_but_changes_grads(lm):
    tok, model = lm
    h = Harness(model, tok)
    site = (h.n_layers // 2, "resid_post")
    target = first_token(tok, " New")
    metric = lambda logits: logits[0, -1, target]

    v0, _, g0 = h.run_with_grad(PROMPT, [site], metric)
    v1, _, g1 = h.run_with_grad(PROMPT, [site], metric, lrp=RLENS)
    assert abs(v1.item() - v0.item()) <= 1e-4 * abs(v0.item()) + 1e-4    
    assert (g1[site] - g0[site]).abs().max() > 1e-3 * g0[site].abs().max()  