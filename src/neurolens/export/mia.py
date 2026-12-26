"""The vLLM-Hook side of exported lenses and probes: import this module, then use analyzer "neurolens".

    import neurolens.export.mia
    llm = MiaLLM(model=..., worker_name="capture_hs", analyzer_name="neurolens", config_file=cfg)
    out = llm.generate(prompt, sampling_params)
    llm.analyze(analyzer_spec={"config": cfg}, probes=out[0].probes)

It works on captured hidden states alone, without the model and without NeuroLens's harness.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def _rows(entry):
    """(n, hidden) float32: every captured token, in order, without padding."""
    passes = entry["hidden_states"]
    lens = entry.get("pass_lens") or [None] * len(passes)
    return torch.cat([(t[None] if t.dim() == 1 else t[:n]).float() for t, n in zip(passes, lens) if t is not None])


class NeuroLensAnalyzer:
    ACCEPTS = "hs"

    def __init__(self, hook_dir=None, layer_to_heads=None):
        self.hook_dir = hook_dir
        self._loaded = {}

    def _load(self, path):
        path = str(path)
        if path not in self._loaded:
            spec = json.loads(Path(path).read_text())["neurolens"]
            weights = load_file(str(Path(path).with_name(spec["weights"])))
            self._loaded[path] = spec, {k: v.float() for k, v in weights.items()}
        return self._loaded[path]

    def analyze(self, analyzer_spec=None, run_id=None, probes=None):
        """analyzer_spec: {"config": the exported json, "k": words per layer for a lens (default 10)}.

        Lens: {"lens": {layer: {"ids": (n, k), "probs": (n, k)}}}, probe: {"probe": {"labels": [...],
        "probs": (n, classes)}}. n counts the captured tokens; layers are NeuroLens layers (from 0)."""
        if not analyzer_spec or "config" not in analyzer_spec:
            raise ValueError('analyzer_spec needs {"config": path of the exported json}')
        spec, w = self._load(analyzer_spec["config"])

        if spec["kind"] not in ("lens", "probe"):
            raise ValueError(f"nothing to read with a {spec['kind']!r} export; use vLLM-Hook's hidden_states analyzer")
        
        if probes is None:
            from mia.artifacts import load_and_merge_hs_cache
            probes = load_and_merge_hs_cache(self.hook_dir, run_id)
        states = {int(e["layer_num"]) - 1: _rows(e) for e in probes["hs_cache"].values()}
        out = {}
        for layer in sorted(states):
            x = states[layer]
            if spec["kind"] == "probe":
                if f"A.{layer}" in w:
                    probs = (x @ w[f"A.{layer}"].T + w[f"b.{layer}"]).softmax(-1)
                    return {"probe": {"labels": spec["labels"], "probs": probs}}
                continue
            if f"A.{layer}" in w:
                x = x @ w[f"A.{layer}"].T
            if f"b.{layer}" in w:
                x = x + w[f"b.{layer}"]
            probs = self._words(x, spec, w).softmax(-1)
            ranked = probs.masked_fill(w["excluded"].bool(), -1.0) if "excluded" in w else probs
            p, ids = ranked.topk(analyzer_spec.get("k", 10))
            out[layer] = {"ids": ids, "probs": p}
        if spec["kind"] == "probe":
            raise ValueError(f"the probe's layer was not captured; got layers {sorted(states)}")
        return {"lens": out}

    @staticmethod
    def _words(x, spec, w):
        """The model's own readout: final norm, unembedding, final soft-cap."""
        if spec["norm"] == "layernorm":
            x = x - x.mean(-1, keepdim=True)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + spec["eps"]) * w["norm.weight"]
        if "norm.bias" in w:
            x = x + w["norm.bias"]
        logits = x @ w["unembed.weight"].T
        if "unembed.bias" in w:
            logits = logits + w["unembed.bias"]
        cap = spec.get("softcap")
        return cap * torch.tanh(logits / cap) if cap else logits


def register():
    """Make the analyzer known to vLLM-Hook under the name "neurolens"."""
    from mia.registry import PluginRegistry
    PluginRegistry.register_analyzer("neurolens", NeuroLensAnalyzer)


try:
    register()
except ModuleNotFoundError as e:
    if e.name is None or e.name.split(".")[0] != "mia":
        raise