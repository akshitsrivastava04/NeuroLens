"""Export steering artifacts for the vLLM-Hook (MIA) steer worker.

Built from public IBM/vLLM-Hook v1.0.2: docs/configs.md and mia/workers/steer_worker.py.
MIA `optimal_layer = N` steers the output of decoder block N = NeuroLens (N, "resid_post").
"""

import hashlib
import json
from pathlib import Path
import torch

from neurolens.findings import Ablation, HeadScores, Steering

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

    The finding's type picks the writer: Steering, Ablation or HeadScores (from head_dla, head_atp, ...).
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