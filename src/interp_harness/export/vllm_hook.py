"""Export steering artifacts for the vLLM-Hook (MIA) steer worker.

Built from public IBM/vLLM-Hook v1.0.2: docs/configs.md and mia/workers/steer_worker.py.
MIA `optimal_layer = N` steers the output of decoder block N = NeuroLens (N, "resid_post").
"""

import hashlib
import json
from pathlib import Path

import torch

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