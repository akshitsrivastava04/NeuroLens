"""Export steering artifacts for the vLLM-Hook (MIA) steer worker.

Built from public IBM/vLLM-Hook v1.0.2: docs/configs.md and mia/workers/steer_worker.py.
MIA `optimal_layer = N` steers the output of decoder block N = NeuroLens (N, "resid_post").
"""

import dataclasses
import hashlib
import json
import math

from pathlib import Path
import torch

from safetensors.torch import save_file

from neurolens.findings import Ablation, HeadScores, LayerScores, Lens, ProbeAt, Report, Steering
from neurolens.utils.tokens import token_texts

TARGET = "IBM/vLLM-Hook v1.0.2"
METHODS = ("add_vector", "adjust_rs")
POSITIONS = ("all_tokens", "last_token")
PHASES = ("both", "prefill", "decode")

def _layers(sites):
    """MIA steers decoder-block outputs only: accept (layer, 'resid_post') sites."""
    out = []
    for layer, name in sites:
        if name != "resid_post":
            raise ValueError(f"vLLM-Hook steers decoder-block outputs; {(layer, name)} has no "
                             f"equivalent there. Use ({layer}, 'resid_post').")
        out.append(int(layer))
    return out

def prompt_hash(prompts):
    """short, stable fingerprint of the prompts a direction was computed from """
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]

def mean_projection(acts, direction):
    """Mean projection of activations (N, hidden) onto the unit direction: adjust_rs's avg_proj."""
    d = torch.as_tensor(direction).float()
    return float((acts.float() @ (d / d.norm())).mean())

def export_steering(out_dir, name, model_id, direction, sites, method="add_vector", coefficient=1.0, avg_proj=None, positions="all_tokens", phase="both", provenance=None):
    """Write <name>.pt (vector) and <name>.json (MIA config) into out_dir.

    vector_path in the JSON is out_dir/<name>.pt as given: MIA resolves it against the
    working directory, so pass a relative out_dir if the config should travel with a repo.
    Returns the config path.
    """
    if method not in METHODS or positions not in POSITIONS or phase not in PHASES:
        raise ValueError(f"method in {METHODS}, positions in {POSITIONS}, phase in {PHASES}")
    layers = _layers(sites)

    d = torch.as_tensor(direction).detach().float().cpu().reshape(-1).contiguous()
    if method == "adjust_rs":
        if avg_proj is None: 
            raise ValueError("adjust_rs needs avg_proj (see mean_projection)")
        data = {"dir": d / d.norm(), "avg_proj": torch.tensor(float(avg_proj))}
    else: 
        data = {"dir": d} 

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vec_path = out_dir / f"{name}.pt"
    torch.save(data, vec_path)  

    steering = {"method": method,
                "optimal_layer": layers[0] if len(layers) == 1 else layers,
                "vector_path": str(vec_path),
                "positions": positions,
                "phase": phase}

    if method == "add_vector":
        steering["coefficient"] = float(coefficient)

    config = {"model_info": {"name": name, "model_id": model_id,
                             "note": "Exported by NeuroLens. MIA ignores model_info.",
                             "neurolens": {"target": TARGET,
                                           "sites": [list(s) for s in sites],
                                           **(provenance or {})}},
              "steering": steering}
    cfg_path = out_dir / f"{name}.json"
    cfg_path.write_text(json.dumps(config, indent=4))
    return cfg_path

_WRITERS = {}

def writes(kind):
    """Register the function that exports findings of type `kind`."""
    def register(f):
        _WRITERS[kind] = f
        return f
    return register

def export(finding, out_dir, name, h, provenance=None, **options):
    """Write the vLLM-Hook files for a finding and return the config path.

    The finding's type picks the writer: Steering, Ablation, HeadScores (from head_dla, head_atp, ...),
    Lens, ProbeAt, LayerScores or Report. Lenses and probes need neurolens.export.mia on the vLLM-Hook
    side; a Report is a plain JSON file, not a vLLM-Hook config.
    options go to that writer; h is the Harness the finding came from.
    """
    for kind in type(finding).__mro__:
        if kind in _WRITERS:
            return _WRITERS[kind](finding, out_dir, name, h, provenance or {}, **options)
    raise TypeError(f"can't export a {type(finding).__name__}; wrap it in one of: "
                    f"{', '.join(sorted(k.__name__ for k in _WRITERS))} (neurolens.findings)")

def _model_id(h):
    return getattr(h.model.config, "_name_or_path", "") or "unknown"

def _check_direction(h, direction, sites):
    """MIA silently skips layers the model doesn't have, so refuse them here."""
    if torch.as_tensor(direction).numel() != h.hidden:
        raise ValueError(f"the direction has {torch.as_tensor(direction).numel()} values, the model {h.hidden}")
    if not sites:
        raise ValueError("no sites to steer")
    for layer in _layers(sites):
        if not 0 <= layer < h.n_layers:
            raise ValueError(f"layer {layer} is not in 0..{h.n_layers - 1}")

@writes(Steering)
def _steering(f, out_dir, name, h, provenance, positions="all_tokens", phase="both"):
    _check_direction(h, f.vector, [f.site])
    return export_steering(out_dir, name, _model_id(h), f.vector, [f.site], coefficient=f.alpha,
                           positions=positions, phase=phase, provenance={"kind": "steering", **provenance})

@writes(Ablation)
def _ablation(f, out_dir, name, h, provenance, positions="all_tokens", phase="both"):
    """adjust_rs moves the projection on the direction to avg_proj; 0 removes it."""
    _check_direction(h, f.direction, f.sites)
    return export_steering(out_dir, name, _model_id(h), f.direction, f.sites, method="adjust_rs", avg_proj=0.0,
                           positions=positions, phase=phase, provenance={"kind": "ablation", **provenance})

@writes(HeadScores)
def _heads(f, out_dir, name, h, provenance, k=10, mode="last_token"):
    """The k strongest heads as Q/K capture targets, their scores next to them in model_info."""
    if mode not in POSITIONS:
        raise ValueError(f"mode in {POSITIONS}")
    top = f.top(k)
    if not top:
        raise ValueError("no heads to export")
    n_heads = h.model.config.num_attention_heads
    for layer, head, _ in top:
        if not (0 <= layer < h.n_layers and 0 <= head < n_heads):
            raise ValueError(f"head {(layer, head)} is not in the model ({h.n_layers} layers, {n_heads} heads)")
    config = {"model_info": {"name": name, "model_id": _model_id(h),
                             "note": "Exported by NeuroLens. MIA ignores model_info.",
                             "neurolens": {"target": TARGET, "kind": "heads",
                                           "scores": [[l, i, s] for l, i, s in top], **provenance}},
              "params": {"important_heads": [[l, i] for l, i, _ in top]},
              "hookq": {"hookq_mode": mode}}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(config, indent=4))
    return path


def hidden_state_index(layer):
    """MIA counts hidden states from 1: index i is the output of block i - 1, our (i - 1, "resid_post")."""
    return layer + 1

def _compact(t):
    """Contiguous CPU copy, in bfloat16 when that loses nothing (most checkpoints are stored that way)."""
    t = t.detach().cpu().contiguous()
    half = t.to(torch.bfloat16)
    return half if torch.equal(half.to(t.dtype), t) else t.clone()

def _write_reader(out_dir, name, h, layers, mode, kind, tensors, spec, provenance):
    """Config + tensors: which hidden states to capture, and what NeuroLens knows about them."""
    if mode not in POSITIONS:
        raise ValueError(f"mode in {POSITIONS}")
    for layer in layers:
        if not 0 <= layer < h.n_layers:
            raise ValueError(f"layer {layer} is not in 0..{h.n_layers - 1}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / f"{name}.safetensors"
    save_file({k: _compact(v) for k, v in tensors.items()}, str(weights))
    config = {"model_info": {"name": name, "model_id": _model_id(h),
                             "note": "Exported by NeuroLens. MIA ignores model_info.",
                             "neurolens": {"target": TARGET, "kind": kind, **provenance}},
              "hidden_states": {"layers": [hidden_state_index(l) for l in layers], "mode": mode},
              "neurolens": {"kind": kind, "weights": weights.name, **spec}}
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(config, indent=4))
    return path

@writes(Lens)
def _lens(f, out_dir, name, h, provenance, mode="last_token", filter_readout=False):
    """The maps plus the model's final norm and unembedding, so the analyzer needs no model."""
    layers = sorted(f.maps)
    if not layers:
        raise ValueError("the lens has no layers")
    norm, unembed = h.adapter.module(h.model, "final_norm"), h.adapter.module(h.model, "unembed")
    layernorm = h.adapter.norm == "layernorm"
    tensors = {"norm.weight": norm.weight.float() + h.adapter.norm_offset, "unembed.weight": unembed.weight}
    for key, t in (("norm.bias", getattr(norm, "bias", None)), ("unembed.bias", getattr(unembed, "bias", None))):
        if t is not None:
            tensors[key] = t
    for l, (A, b) in f.maps.items():
        if A is not None:
            if A.shape != (h.hidden, h.hidden):
                raise ValueError(f"layer {l}: the map is {tuple(A.shape)}, expected {(h.hidden, h.hidden)}")
            tensors[f"A.{l}"] = A
        if b is not None:
            tensors[f"b.{l}"] = b
    if filter_readout:
        from neurolens.methods.jpp_weights import readout_exclusion_mask
        tensors["excluded"] = readout_exclusion_mask(h.tok, unembed.weight.shape[0]).float()
    eps = norm.eps if layernorm else getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    spec = {"norm": h.adapter.norm, "eps": float(eps),
            "softcap": getattr(h.model.config, "final_logit_softcapping", None)}
    return _write_reader(out_dir, name, h, layers, mode, "lens", tensors, spec, provenance)

@writes(ProbeAt)
def _probe(f, out_dir, name, h, provenance, mode="last_token"):
    [layer] = _layers([f.site])
    W, b = f.probe.weight, f.probe.bias
    if W.shape[1] != h.hidden:
        raise ValueError(f"the probe reads {W.shape[1]} values, the model has {h.hidden}")
    labels = [str(x) for x in f.labels] if f.labels is not None else [str(i) for i in range(len(b))]
    if len(labels) != len(b):
        raise ValueError(f"{len(labels)} labels for {len(b)} classes")
    return _write_reader(out_dir, name, h, [layer], mode, "probe", {f"A.{layer}": W, f"b.{layer}": b},
                         {"labels": labels}, provenance)


def _label(key):
    """(3, "mlp_out") -> "3.mlp_out"; an edge -> "0.embed->3.mlp_in"."""
    if isinstance(key, tuple):
        return ("->" if isinstance(key[0], tuple) else ".").join(_label(x) for x in key)
    return str(key)

@writes(LayerScores)
def _layer_scores(f, out_dir, name, h, provenance, k=10, mode="last_token"):
    """Capture the output of every block that holds one of the k strongest scores; all scores go along."""
    top = f.top(k)
    if not top:
        raise ValueError("no scores inside a layer")
    layers = sorted({l for key, _, _ in top for l in f.layers_of(key)})
    return _write_reader(out_dir, name, h, layers, mode, "layers",
                         {_label(key): torch.as_tensor(s).float() for key, s in f.scores.items()},
                         {"top": [[_label(key), index, s] for key, index, s in top]}, provenance)

def _plain(x, max_values):
    """x with only what JSON can hold; NaN and infinity become null, oversized tensors their shape."""
    if torch.is_tensor(x):
        if x.numel() > max_values:
            return {"omitted": f"{x.numel()} values", "shape": list(x.shape)}
        return _plain(x.tolist(), max_values)
    if dataclasses.is_dataclass(x):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {_label(key): _plain(v, max_values) for key, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v, max_values) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    raise TypeError(f"a report can't hold a {type(x).__name__}")

@writes(Report)
def _report(f, out_dir, name, h, provenance, max_values=10_000):
    """The result as JSON, with the prompt's tokens so per-token scores can be read back."""
    report = {"model_info": {"name": name, "model_id": _model_id(h),
                             "note": "A NeuroLens report, not a vLLM-Hook config.",
                             "neurolens": {"kind": "report", "method": f.method, **provenance}},
              "result": _plain(f.result, max_values)}
    if f.prompt is not None:
        report["tokens"] = token_texts(h.tok, h._encode(f.prompt)[0][0].tolist())
    text = json.dumps(report, indent=4, allow_nan=False)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(text)
    return path