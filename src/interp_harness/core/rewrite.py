"""The code to tap the sites in a model and rewrite the graph to use the tap sites."""

import re
import torch
from torch.fx.graph import CodeGen
from interp_harness.core.sites import find_sites 

def add_taps(ep, n_layers, wanted):
    """Return a runnable model that outputs (logits, *tapped_activations) for the given sites."""

    src = ep.module()
    sites = find_sites(src.graph, n_layers)
    taps = [sites[key] for key in wanted]

    new = torch.fx.Graph()
    new._codegen = CodeGen()
    env = {}
    for node in src.graph.nodes:
        if node.op == "output":
            orig = node.args[0]
            orig = list(orig) if isinstance(orig, (tuple, list)) else [orig]
            new.output(tuple(env[n] for n in orig + taps))
        else:
            env[node] = new.node_copy(node, lambda n: env[n])

    gm = torch.fx.GraphModule(src, new)
    gm.graph.lint()

    for t in taps:
        if re.search(rf"\b{t.name} = None", gm.code):
            raise RuntimeError(f"Tap {t.name} is freed before return")
    return gm