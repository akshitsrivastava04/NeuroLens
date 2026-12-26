import json

import pytest
import torch

from neurolens.core.runtime import Harness
from neurolens.export import export
from neurolens.findings import Ablation, HeadScores, Steering
from neurolens.grad.attribution import logit_diff
from neurolens.methods.heads import head_atp, head_atp_graddrop, head_dla
from neurolens.write.ablate import directional_ablate
from neurolens.write.steer import steer

PROMPT = "The India Gate is in the city of"

def _read(path):
    cfg = json.loads(path.read_text())
    s = cfg.get("steering")
    return cfg, (torch.load(s["vector_path"], weights_only=True) if s else None)

def _serve(h, steering, data):
    """vLLM-Hook's public steering formulas, as hooks on the stock HF model."""
    d = data["dir"].to(h.device)
    layers = steering["optimal_layer"]

    def edit(x):
        if steering["method"] == "add_vector":
            return x + steering["coefficient"] * d
        return x + (data["avg_proj"].to(h.device) - x @ d).unsqueeze(-1) * d

    hook = lambda m, i, o: (edit(o[0]), *o[1:]) if isinstance(o, tuple) else edit(o)
    blocks = h.adapter.module(h.model, "layers")
    handles = [blocks[l].register_forward_hook(hook) for l in (layers if isinstance(layers, list) else [layers])]
    try:
        ids, mask = h._encode(PROMPT)
        with torch.no_grad():
            return h.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    finally:
        for x in handles:
            x.remove()


def _direction(h, scale=1.0):
    return scale * torch.randn(h.hidden, generator=torch.Generator().manual_seed(1)).to(h.device)


def _close(a, b, rtol=2e-3):
    return torch.allclose(a, b, atol=rtol * b.abs().max().item())


def test_steering_does_the_same_when_served(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    site, v = (h.n_layers // 2, "resid_post"), _direction(h)
    cfg, data = _read(export(Steering(v, site, 3.0), tmp_path, "s", h))
    ours = steer(h, PROMPT, site, v, alpha=3.0)
    assert _close(_serve(h, cfg["steering"], data), ours)
    assert not _close(h.run(PROMPT)[0], ours)


def test_ablation_does_the_same_when_served(lm, tmp_path):
    """Any vector length must work: the exporter normalises, as adjust_rs needs a unit direction."""
    tok, model = lm
    h = Harness(model, tok)
    sites, d = [(l, "resid_post") for l in range(1, h.n_layers)], _direction(h, 7.0)
    cfg, data = _read(export(Ablation(d, sites), tmp_path, "a", h))
    assert cfg["steering"]["method"] == "adjust_rs" and data["avg_proj"] == 0
    ours, _ = directional_ablate(h, PROMPT, d, sites)
    assert _close(_serve(h, cfg["steering"], data), ours)
    assert not _close(h.run(PROMPT)[0], ours)


def test_every_head_method_exports(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    metric = logit_diff(5, 9)
    clean = tok(PROMPT, return_tensors="pt")["input_ids"][0]
    corrupt = clean.clone()
    corrupt[1] = clean[2]
    results = {"dla": head_dla(h, PROMPT, 5, 9), "atp": head_atp(h, clean, corrupt, metric),
               "star": head_atp_graddrop(h, clean, corrupt, metric, layers=[0, 1])}
    for name, r in results.items():
        cfg, _ = _read(export(r, tmp_path, name, h, k=3))
        flat = sorted(((abs(v), l, i) for l, s in r.items() for i, v in enumerate(s.tolist())), reverse=True)[:3]
        assert cfg["params"]["important_heads"] == [[l, i] for _, l, i in flat], name
        assert cfg["hookq"] == {"hookq_mode": "last_token"}
        assert [s[:2] for s in cfg["model_info"]["neurolens"]["scores"]] == cfg["params"]["important_heads"]


def test_head_scores_are_a_plain_dict():
    r = HeadScores({2: torch.tensor([0.1, -5.0]), 0: torch.tensor([3.0, 0.0])})
    assert isinstance(r, dict) and r[2][1] == -5
    assert [f[:2] for f in r.top(2)] == [(2, 1), (0, 0)]


def test_refuses_what_vllm_hook_would_ignore(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    v = _direction(h)
    with pytest.raises(TypeError, match="Steering"):
        export({0: torch.zeros(3)}, tmp_path, "x", h)
    with pytest.raises(ValueError, match="not in 0"):
        export(Steering(v, (h.n_layers, "resid_post")), tmp_path, "x", h)
    with pytest.raises(ValueError, match="resid_post"):
        export(Steering(v, (0, "mlp_out")), tmp_path, "x", h)
    with pytest.raises(ValueError, match="values"):
        export(Steering(v[:-1], (0, "resid_post")), tmp_path, "x", h)
    with pytest.raises(ValueError, match="not in the model"):
        export(HeadScores({0: torch.ones(h.model.config.num_attention_heads + 1)}), tmp_path, "x", h, k=99)
    with pytest.raises(ValueError, match="no sites"):
        export(Ablation(v, []), tmp_path, "x", h)
    assert not list(tmp_path.iterdir())