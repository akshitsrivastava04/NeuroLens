"""model's output node created inside the module but used outside it"""

import re 
import torch
from interp_harness.adapters.base import LLAMA_LIKE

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
        (attn_out,) = module_outputs(graph, f"{L}.{a.attn}")
        (mlp_out,) = module_outputs(graph, f"{L}.{a.mlp}")
        (resid_post,) = module_outputs(graph, L)
        (resid_mid,) = [u for u in attn_out.users if u.target == torch.ops.aten.add.Tensor]
        sites[(i, "resid_pre")] = embed if i == 0 else sites[(i - 1, "resid_post")]
        sites[(i, "attn_out")] = attn_out
        sites[(i, "resid_mid")] = resid_mid
        sites[(i, "mlp_out")] = mlp_out
        sites[(i, "resid_post")] = resid_post
    return sites

