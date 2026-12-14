import types

import pytest
import torch

from neurolens.core.capture import capture
from neurolens.core.lrp import RLENS, LrpRules, find_lrp_nodes
from neurolens.core.runtime import Harness
from neurolens.adapters import get_adapter

PROMPT = "The capital of India is"
pytestmark = pytest.mark.rms_only

@pytest.fixture(autouse=True)
def _rms_only(request):
    if "lm" in request.fixturenames:
        if get_adapter(request.getfixturevalue("lm")[1]).norm != "rms":
            pytest.skip("LRP rules are implemented for RMSNorm families only")

def _patch_reference(model, rules):
    """Reference LRP by swapping module forwards (jpp_lens style). Test-only."""
    def norm_fwd(self, x):
        dtype = x.dtype
        x32 = x.to(torch.float32)
        scale = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        if rules.ln:
            scale = scale.detach()
        return self.weight * (x32 * scale).to(dtype)

    def mlp_fwd(self, x):
        z = self.gate_proj(x)
        act = z * torch.sigmoid(z).detach() if rules.identity else self.act_fn(z)
        p = act * self.up_proj(x)
        if rules.half:
            p = 0.5 * p + 0.5 * p.detach()
        return self.down_proj(p)

    patched = [model.model.norm]
    for layer in model.model.layers:
        patched += [layer.input_layernorm, layer.post_attention_layernorm]
    for m in patched:
        m.forward = types.MethodType(norm_fwd, m)
    for layer in model.model.layers:
        layer.mlp.forward = types.MethodType(mlp_fwd, layer.mlp)
        patched.append(layer.mlp)
    return patched


def _restore(patched):
    for m in patched:
        m.__dict__.pop("forward", None)     


def test_finds_expected_nodes(lm):
    tok, model = lm
    enc = tok(PROMPT, return_tensors="pt")
    nodes = find_lrp_nodes(capture(model, enc["input_ids"], enc["attention_mask"]).module().graph)
    n = model.config.num_hidden_layers
    assert len(nodes["ln"]) == 2 * n + 1        
    assert len(nodes["silu"]) == n and len(nodes["gate_mul"]) == n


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
    target = tok.encode(" New", add_special_tokens=False)[0]
    metric = lambda logits: logits[0, -1, target]

    value, _, grads = h.run_with_grad(PROMPT, sites, metric, lrp=rules)   

    enc = tok(PROMPT, return_tensors="pt")
    patched = _patch_reference(model, rules)
    try:
        embeds = model.model.embed_tokens(enc["input_ids"]).detach().requires_grad_(True)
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
    target = tok.encode(" New", add_special_tokens=False)[0]
    metric = lambda logits: logits[0, -1, target]

    v0, _, g0 = h.run_with_grad(PROMPT, [site], metric)
    v1, _, g1 = h.run_with_grad(PROMPT, [site], metric, lrp=RLENS)
    assert abs(v1.item() - v0.item()) <= 1e-4 * abs(v0.item()) + 1e-4    
    assert (g1[site] - g0[site]).abs().max() > 1e-3 * g0[site].abs().max()  