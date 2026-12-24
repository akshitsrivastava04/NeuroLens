"""model's output node created inside the module but used outside it"""

import re 
import torch
from neurolens.adapters.base import LLAMA_LIKE

def _scope(node):
    """Innermost module path that produced this node, e.g `model.model.layers.3.mlp`"""
    stack = node.meta.get("nn_module_stack", [])
    if not stack:
        return None 
    path, _module_type = list(stack.values())[-1]
    path = re.sub(r"\[(\d+)\]", r".\1", path) 
    return path.replace("L['self']", "").replace("L__self__.", "")

def _inside(node, prefix):
    s = _scope(node)
    return s is not None and (s == prefix or s.startswith(prefix + "."))

def module_outputs(graph, prefix):
    """Nodes created inside module `prefix` but used outside it"""
    return[
        n for n in graph.nodes
        if _inside(n, prefix) and any(not _inside(u, prefix) for u in n.users)
    ]    

def module_input(graph, prefix):
    """The one activation computed outside module `prefix` and read inside it."""
    found = [
        n for n in graph.nodes
        if n.op == "call_function" and not _inside(n, prefix)
        and isinstance(n.meta.get("val"), torch.Tensor)
        and any(_inside(u, prefix) for u in n.users)
    ]
    if len(found) != 1:
        raise ValueError(f"expected one input to {prefix}, found {len(found)}")
    return found[0]

def layer_prefix(graph, layers_name="layers"):
    """Find the path template for decoder layers, e.g. 'model.layers'."""
    pat = re.compile(rf"(.*\.{re.escape(layers_name)})\.\d+")
    for n in graph.nodes:
        s = _scope(n)
        m = s and pat.match(s)
        if m:
            return m.group(1)
    raise ValueError(f"no '{layers_name}' decoder layers found in graph")

def find_sites(graph, n_layers, adapter=None):
    """Map (layer, site_name) -> graph node, using the adapter's module names."""
    a = adapter or LLAMA_LIKE
    names = a.graph_names()
    base = layer_prefix(graph, names["layers"])
    sites = {}
    (embed,) = module_outputs(graph, base.rsplit(".", 1)[0] + "." + names["embed"])
    sites[(0, "embed")] = embed
    for i in range(n_layers):
        L = f"{base}.{i}"
        (attn_out,) = module_outputs(graph, f"{L}.{a.attn_writer}")
        (mlp_out,) = module_outputs(graph, f"{L}.{a.mlp_writer}")
        attn = [n for n in graph.nodes if n.op == "call_function" and "scaled_dot_product_attention" in str(n.target) and _inside(n, f"{L}.{a.attn}")]
        if len(attn) == 1:                                  
            (sdpa,) = attn
            sites[(i, "attn_q")], sites[(i, "attn_k")], sites[(i, "attn_v")] = sdpa.args[:3]
            sites[(i, "attn_z")] = sdpa
        else:
            mm = [n for n in graph.nodes if n.op == "call_function" and n.target == torch.ops.aten.matmul.default and _inside(n, f"{L}.{a.attn}")]
            if len(mm) == 2: 
                scores, z = mm 
                kt = scores.args[1]
                assert kt.target == torch.ops.aten.transpose.int, "eager attention: expected q @ k.transpose(-2, -1)"
                sites[(i, "attn_q")], sites[(i, "attn_k")] = scores.args[0], kt.args[0]
                sites[(i, "attn_v")], sites[(i, "attn_z")] = z.args[1], z

        (resid_post,) = module_outputs(graph, L)
        (resid_mid,) = [u for u in attn_out.users if u.target == torch.ops.aten.add.Tensor]
        sites[(i, "resid_pre")] = embed if i == 0 else sites[(i - 1, "resid_post")]
        sites[(i, "attn_out")] = attn_out
        sites[(i, "resid_mid")] = resid_mid

        down = f"{L}.{a.mlp}.{a.mlp_down}"
        if any(_inside(n, down) for n in graph.nodes):
            sites[(i, "mlp_act")] = module_input(graph, down)

        sites[(i, "mlp_out")] = mlp_out
        sites[(i, "resid_post")] = resid_post
    return sites

def _reader(graph, prefix):
    """The op inside module `prefix` that reads the residual stream from outside it."""
    for n in graph.nodes:
        if (n.op == "call_function" and _inside(n, prefix)
                and n.target != torch.ops.aten._assert_tensor_metadata.default
                and n.args and isinstance(n.args[0], torch.fx.Node)
                and n.args[0].op == "call_function" and not _inside(n.args[0], prefix)):
            return n
    raise ValueError(f"no residual-stream read found inside {prefix}")


def find_receivers(graph, n_layers, adapter=None):
    """Map (layer, 'attn_in' | 'mlp_in' | 'readout_in') -> the norm node that reads the stream."""
    a = adapter or LLAMA_LIKE
    names = a.graph_names()
    base = layer_prefix(graph, names["layers"])
    out = {}
    for i in range(n_layers):
        L = f"{base}.{i}"
        out[(i, "attn_in")] = _reader(graph, f"{L}.{a.attn_norm}")
        out[(i, "mlp_in")] = _reader(graph, f"{L}.{a.mlp_norm}")
    out[(n_layers, "readout_in")] = _reader(graph, base.rsplit(".", 1)[0] + "." + names["final_norm"])
    return out

