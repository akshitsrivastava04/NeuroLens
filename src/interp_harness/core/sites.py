"""model's output node created inside the module but used outside it"""

import re 
import torch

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

def layer_prefix(graph):
    """Find the path template for decoder layer"""
    for n in graph.nodes:
        s = _scope(n)
        m = s and re.match(r"(.*\.layers)\.\d+", s)
        if m: 
            return m.group(1)
    raise ValueError("No layer prefix found in graph")

def find_sites(graph, n_layers):
    """Map (layer, site_name) -> graph node."""
    base = layer_prefix(graph)
    sites = {}
    embed_prefix = base.rsplit(".", 1)[0] + ".embed_tokens"
    (embed,) = module_outputs(graph, embed_prefix)
    sites[(0, "embed")] = embed
    for i in range(n_layers):
        L = f"{base}.{i}"
        (attn_out,) = module_outputs(graph, f"{L}.self_attn")
        (mlp_out,) = module_outputs(graph, f"{L}.mlp")
        (resid_post,) = module_outputs(graph, L)
        (resid_mid,) = [u for u in attn_out.users if u.target == torch.ops.aten.add.Tensor]
        sites[(i, "attn_out")] = attn_out
        sites[(i, "resid_mid")] = resid_mid
        sites[(i, "mlp_out")] = mlp_out
        sites[(i, "resid_post")] = resid_post
    return sites

