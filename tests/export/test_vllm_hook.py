import json

import pytest
import torch

from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness
from neurolens.export.vllm_hook import export_steering, mean_projection

PROMPT = "The Eiffel Tower is in the city of"

def _mia_rows(rows, cfg, data):
    """MIA's _steer_rows formulas (public steer_worker.py), on a full residual stream."""

    d = data["dir"].to(rows.dtype)
    if cfg["method"] == "add_vector":
        return rows + cfg["coefficient"] * d
    p = rows @ d
    return rows + (data["avg_proj"] - p).unsqueeze(-1) * d

def test_files_load_weights_only(tmp_path):
    d = torch.randn(16)
    cfg_path = export_steering(tmp_path, "v", "m", d, [(3, "resid_post")], coefficient=2.0)
    cfg = json.loads(cfg_path.read_text())
    s = cfg["steering"]
    assert s["method"] == "add_vector" and s["optimal_layer"] == 3 and s["coefficient"] == 2.0
    data = torch.load(s["vector_path"], weights_only=True)
    assert torch.equal(data["dir"], d)


def test_rejects_non_resid_sites(tmp_path):
    with pytest.raises(ValueError):
        export_steering(tmp_path, "v", "m", torch.randn(16), [(3, "mlp_out")])

def test_adjust_rs_sets_projection(tmp_path):
    acts = torch.randn(50, 16) * 3
    d = torch.randn(16) * 7                                      
    target = mean_projection(acts, d)
    cfg_path = export_steering(tmp_path, "v", "m", d, [(0, "resid_post")],
                               method="adjust_rs", avg_proj=target)
    cfg = json.loads(cfg_path.read_text())["steering"]
    data = torch.load(cfg["vector_path"], weights_only=True)
    out = _mia_rows(acts, cfg, data)
    assert torch.allclose(out @ data["dir"], torch.full((50,), target), atol=1e-4)

def test_mia_layer_n_is_our_resid_post(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    N = h.n_layers // 2
    d = torch.randn(h.hidden, generator=torch.Generator().manual_seed(0)).to(h.device)
    cfg_path = export_steering(tmp_path, "v", "m", d, [(N, "resid_post")], coefficient=4.0)
    cfg = json.loads(cfg_path.read_text())["steering"]
    data = torch.load(cfg["vector_path"], weights_only=True)

    def hook(_m, _inp, out):                                      
        if isinstance(out, tuple):
            return (_mia_rows(out[0], cfg, {"dir": data["dir"].to(out[0].device)}),) + out[1:]
        return _mia_rows(out, cfg, {"dir": data["dir"].to(out.device)})

    handle = get_adapter(model).module(model, "layers")[N].register_forward_hook(hook)
    try:
        ids, mask = h._encode(PROMPT)
        ref = model(input_ids=ids, attention_mask=mask).logits
    finally:
        handle.remove()

    ours, _ = h.run(PROMPT, adds={(N, "resid_post"): (cfg["coefficient"] * d, None)})
    assert torch.allclose(ours, ref, atol=1e-4 * ref.abs().max().item())