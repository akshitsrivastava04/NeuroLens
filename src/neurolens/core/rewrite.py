"""The code to tap the sites in a model and rewrite the graph to use the tap sites."""

import re
import torch
from torch.fx.graph import CodeGen

from neurolens.core.lrp import apply_lrp, find_lrp_nodes
from neurolens.core.sites import _inside, _scope, find_receivers, find_sites



def rewrite(ep, n_layers, taps=(), patches=(), adds=(), projects=(), lrp=None, adapter=None):
    """
    Build a plain GraphModule with taps and patch points

    forward(input_ids, attention_mask, *patch_args) -> (logits, *tapped)
    patch_args = (value, mask) per patch, then one tensor per add, then one per project.
    Adds on receiver sites ((l, 'attn_in'|'mlp_in'), (L, 'readout_in')) feed only that
    norm's read of the stream: an edge add. Taps return post-patch values.
    """

    src = ep.module()
    sites = find_sites(src.graph, n_layers, adapter)
    receivers = find_receivers(src.graph, n_layers, adapter)
    lookup = {**sites, **receivers}
    tap_nodes = [lookup[k] for k in taps]
    stream_adds = [k for k in adds if k not in receivers]
    patch_at = {sites[k]: k for k in patches}
    add_at = {sites[k]: k for k in stream_adds}
    edge_at = {receivers[k]: k for k in adds if k in receivers}      
    proj_at = {sites[k]: k for k in projects}
    for kind, given, unique in (("patches", patches, patch_at), ("adds", stream_adds, add_at),
                                ("projects", projects, proj_at)):
        if len(unique) != len(given):
            raise ValueError(f"two {kind} name the same graph node, e.g. (l, 'resid_pre') "
                             f"and (l-1, 'resid_post'); use one name per site")
    
    if lrp is not None and adapter is not None and not adapter.lrp_supported:
        raise NotImplementedError(
            "LRP rules are not implemented for families with post-norms (Gemma)")
    lrp_nodes = find_lrp_nodes(src.graph, adapter) if lrp is not None else None
    last_ph = [n for n in src.graph.nodes if n.op == "placeholder"][-1]

    new = torch.fx.Graph()
    new._codegen = CodeGen()
    env, patch_inputs, add_inputs, proj_inputs = {}, {}, {}, {}
    tap_out, fed_reads = [], {}

    def read(n):
        """What the node being copied reads in place of n: the fed cast inside its norm, else env[n]."""
        return fed_reads[n] if n in fed_reads and _inside(node, _scope(n)) else env[n]

    for node in src.graph.nodes:
        if node.op == "output":
            orig = node.args[0]
            orig = list(orig) if isinstance(orig, (tuple, list)) else [orig]
            tap_out = [fed_reads.get(t, env[t]) for t in tap_nodes]
            new.output(tuple([env[n] for n in orig] + tap_out))
            continue

        if node.op == "call_module" and node.target == "_guards_fn":
            continue

        if node in edge_at:                             
            res = node.args[0]
            fed = new.call_function(torch.ops.aten.add.Tensor,
                                    (env[res], add_inputs[edge_at[node]]))
            copy = new.node_copy(node, lambda n: fed if n is res else env[n])
            if node.target == torch.ops.aten.to.dtype:
                # In fp32 this cast returns the stream itself, and the skip connection reads it too:
                # only the norm may see the add.
                fed_reads[node] = copy
                env[node] = new.node_copy(node, lambda n: env[n])
            else:
                env[node] = copy
        else:
            env[node] = new.node_copy(node, read)

        if lrp_nodes is not None:
            env[node] = apply_lrp(new, node, env, lrp, lrp_nodes)

        if node is last_ph:
            for layer, name in patches:
                v = new.placeholder(f"patch_{layer}_{name}")
                m = new.placeholder(f"patch_mask_{layer}_{name}")
                patch_inputs[(layer, name)] = (v, m)

            for layer, name in adds:                        
                add_inputs[(layer, name)] = new.placeholder(f"add_{layer}_{name}")

            for layer, name in projects:
                proj_inputs[(layer, name)] = new.placeholder(f"proj_{layer}_{name}")

        if node in patch_at:
            v, m = patch_inputs[patch_at[node]]
            env[node] = new.call_function(torch.ops.aten.where.self, (m, v, env[node]))

        if node in add_at:
            a = add_inputs[add_at[node]]
            env[node] = new.call_function(torch.ops.aten.add.Tensor, (env[node], a))

        if node in proj_at:
            d = proj_inputs[proj_at[node]]
            xd = new.call_function(torch.ops.aten.mul.Tensor, (env[node], d))
            coef = new.call_function(torch.ops.aten.sum.dim_IntList, (xd, [-1], True))
            along = new.call_function(torch.ops.aten.mul.Tensor, (coef, d))
            env[node] = new.call_function(torch.ops.aten.sub.Tensor, (env[node], along))

    gm = torch.fx.GraphModule(src, new)
    gm.graph.lint()

    for t in tap_out:
        if re.search(rf"\b{t.name} = None", gm.code):
            raise RuntimeError(f"tap {t.name} is freed before return")
    return gm


def add_taps(ep, n_layers, wanted, adapter=None):
    """Taps only (kept so existing tests keep working)."""
    return rewrite(ep, n_layers, taps=wanted, adapter=adapter)
