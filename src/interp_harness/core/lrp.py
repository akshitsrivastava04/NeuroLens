"""LRP as graph rewrites: detach-based propagation rules (Relp / R-lens)

Scope follows jpp_lens's 'rlens' preset (Apache-2.0; independent implementation):
residual-stream RMSNorms + the gated MLP; attention untouched. Forward values are
unchanged (up to SiLU kernel rounding); only gradients change."""

from dataclasses import dataclass
import torch 
from interp_harness.core.sites import _scope
from interp_harness.adapters.base import LLAMA_LIKE

aten = torch.ops.aten 
RESID_NORMS = ("input_layernorm", "post_attention_layernorm")

@dataclass(frozen=True)
class LrpRules:
    ln: bool = True
    identity: bool = True
    half: bool = True

RLENS = LrpRules()

def _is_resid_norm(scope):
    return scope is not None and (
        scope.rsplit(".", 1)[-1] in RESID_NORMS or scope.endswith("model.norm")
    )

def find_lrp_nodes(graph, adapter=None):
    """source-graph nodes each rule rewrites: {'ln': set, 'silu': set, 'gate_mul': set}"""
    mlp = f".{(adapter or LLAMA_LIKE).mlp}"
    ln, silu = set(), set()
    for n in graph.nodes:
        if n.op != "call_function":
            continue
        s = _scope(n)
        if n.target == aten.rsqrt.default and _is_resid_norm(s):
            ln.add(n)
        elif n.target == aten.silu.default and s is not None and mlp in s:
            silu.add(n)
    gate_mul = {
        n for n in graph.nodes
        if n.op == "call_function" and n.target == aten.mul.Tensor
        and any(a in silu for a in n.args)
    }
    return {"ln": ln, "silu": silu, "gate_mul": gate_mul}

def apply_lrp(new, node, env, rules, nodes):
    """The node downstream ops should use in place of `node` (env[node] if no rule applies)."""
    out = env[node]
    if rules.ln and node in nodes["ln"]:
        return new.call_function(aten.detach.default, (out,))
    if rules.identity and node in nodes["silu"]:
        z = env[node.args[0]]
        gate = new.call_function(aten.detach.default,
                                 (new.call_function(aten.sigmoid.default, (z,)),))
        return new.call_function(aten.mul.Tensor, (z, gate))
    if rules.half and node in nodes["gate_mul"]:
        frozen = new.call_function(aten.detach.default, (out,))
        return new.call_function(aten.add.Tensor, (
            new.call_function(aten.mul.Tensor, (out, 0.5)),
            new.call_function(aten.mul.Tensor, (frozen, 0.5)),
        ))
    return out