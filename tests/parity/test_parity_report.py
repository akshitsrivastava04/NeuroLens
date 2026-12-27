"""The parity report on tiny random-weight models: it must pass on NeuroLens and fail on a broken one."""
import importlib.util
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, Gemma2Config, GPT2Config, LlamaConfig

from neurolens.core.runtime import Harness

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "parity_report.py"
spec = importlib.util.spec_from_file_location("parity_report", SCRIPT)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

SMALL = {"vocab_size": 200, "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 4}
CONFIGS = {
    "llama": LlamaConfig(**SMALL, intermediate_size=64, num_key_value_heads=2),
    "gpt2": GPT2Config(vocab_size=200, n_embd=32, n_layer=4, n_head=4),
    "gemma2": Gemma2Config(**SMALL, intermediate_size=64, num_key_value_heads=2, head_dim=8, query_pre_attn_scalar=8),
}
IDS = torch.randint(0, 200, (1, 20), generator=torch.Generator().manual_seed(0))


def _model(family):
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(CONFIGS[family], attn_implementation="eager").eval().requires_grad_(False)


@pytest.mark.parametrize("family", sorted(CONFIGS))
def test_every_check_is_within_tolerance(family):
    r = report.measure(_model(family), None, IDS, modes=("eager",))
    for check in ("forward", "activation", "gradient", "patching", "ablation"):
        assert r[check]["eager"] <= report.TOLERANCE[check], check


def test_a_one_percent_mistake_shows_up_in_every_check(monkeypatch):
    run, grad = Harness.run, Harness.run_with_grad

    def bad_run(self, *args, **kw):
        logits, acts = run(self, *args, **kw)
        return logits * 1.01, {s: a * 1.01 for s, a in acts.items()}

    def bad_grad(self, *args, **kw):
        value, acts, grads = grad(self, *args, **kw)
        return value, acts, {s: g * 1.01 for s, g in grads.items()}

    monkeypatch.setattr(Harness, "run", bad_run)
    monkeypatch.setattr(Harness, "run_with_grad", bad_grad)
    r = report.measure(_model("llama"), None, IDS, modes=("eager",))
    for check in ("forward", "activation", "gradient", "patching", "ablation"):
        assert r[check]["eager"] == pytest.approx(0.01, rel=0.05), check


def test_table_marks_what_is_above_tolerance():
    good = {c: {"eager": 0.0, "compiled": 2e-7} for c in report.TOLERANCE}
    bad = {**good, "patching": {"eager": 0.0, "compiled": 0.3}}
    info = {k: "x" for k in ("device", "torch", "transformers", "neurolens", "date")}
    text = report.table({"good": {"errors": good, **info}, "bad": {"errors": bad, **info}})
    assert text.count("**exact / 3e-01**") == 1
    assert "| good | exact / 2e-07 |" in text