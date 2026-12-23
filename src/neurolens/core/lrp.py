"""LRP as graph rewrites: detach-based propagation rules (Relp / R-lens)

Scope follows jpp_lens's 'rlens' preset (Apache-2.0; independent implementation):
residual-stream norms (RMSNorm or LayerNorm) + the MLP; attention untouched. Forward values are
unchanged (up to SiLU kernel rounding); only gradients change."""

from dataclasses import dataclass
import torch 
from neurolens.core.sites import _scope
from neurolens.adapters.base import LLAMA_LIKE

aten = torch.ops.aten 

@dataclass(frozen=True)
class LrpRules:
    ln: bool = True
    identity: bool = True
    half: bool = True

RLENS = LrpRules()

def find_lrp_nodes(graph, adapter=None):
    """source-graph nodes each rule rewrites: {'ln': set, 'silu': set, 'gate_mul': set}"""
    a = adapter or LLAMA_LIKE
    norms = {a.attn_norm, a.mlp_norm, a.graph_names()["final_norm"]}
    ln, act = set(), set()
    for n in graph.nodes:
        s = _scope(n)
        if n.op != "call_function" or s is None: 
            continue 
        if n.target in (aten.rsqrt.default, aten.layer_norm.default) and s.rsplit(".", 1)[-1] in norms: 
            ln.add(n)
        elif n.target in (aten.silu.default, aten.tanh.default) and f".{a.mlp}" in s:
            act.add(n)
    if not ln or not act:
        raise NotImplementedError("LRP rules: no known residual norm  or MLP activations in this graph")

    gate_mul = {
        n for n in graph.nodes
        if n.op == "call_function" and n.target == aten.mul.Tensor 
        and any(x in act and x.target == aten.silu.default for x in n.args)
    }
    return {"ln": ln, "act": act, "gate_mul": gate_mul}

def _layer_norm_frozen(new, out):
    """layer_norm(x) as (x - mean) * detach (1 / std) * w + b."""

    x, _, w, b, eps = out.args[:5]
    xc = new.call_function(aten.sub.Tensor, (x, new.call_function(aten.mean.dim, (x, [-1], True))))
    var = new.call_function(aten.mean.dim, (new.call_function(aten.mul.Tensor, (xc, xc)), [-1], True))
    inv = new.call_function(aten.rsqrt.default, (new.call_function(aten.add.Tensor, (var, eps)),))
    y = new.call_function(aten.mul.Tensor, (xc, new.call_function(aten.detach.default, (inv,))))
    return new.call_function(aten.add.Tensor, (new.call_function(aten.mul.Tensor, (y, w)), b))

def apply_lrp(new, node, env, rules, nodes):
    """The node downstream ops should use in place of `node` (env[node] if no rule applies)."""
    out = env[node]
    if rules.ln and node in nodes["ln"]:
        if node.target == aten.layer_norm.default:
            return _layer_norm_frozen(new, out)
        return new.call_function(aten.detach.default, (out,))
    if rules.identity and node in nodes["act"]:
        if node.target == aten.tanh.default:
            return new.call_function(aten.detach.default, (out,))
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