"""The benchmark's five ways of doing the same work must agree, and a wrong result must be marked."""
import argparse
import importlib.util
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config, LlamaConfig

from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_v1.py"
spec = importlib.util.spec_from_file_location("bench_v1", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

CONFIGS = {
    "llama": LlamaConfig(vocab_size=200, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=64),
    "gpt2": GPT2Config(vocab_size=200, n_embd=32, n_layer=4, n_head=4),
}
IDS = torch.randint(0, 200, (1, 128), generator=torch.Generator().manual_seed(0))
ARGS = argparse.Namespace(iters=2, warm=1)


def _model(family):
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(CONFIGS[family]).eval().requires_grad_(False)


@pytest.mark.parametrize("family", sorted(CONFIGS))
def test_neurolens_and_hooks_do_the_same_work(family):
    model = _model(family)
    for kind in bench.WORK:
        r = bench.bench(model, None, get_adapter(model), {32: IDS[:, :32], 128: IDS}, kind, "neurolens-eager", ARGS)
        assert r["ok"], kind
        assert set(r["ms"]) == ({"32", "128"} if kind in bench.AT_EVERY_LENGTH else {"128"})


def test_every_edit_changes_the_output():
    """Otherwise agreeing would prove nothing."""
    model = _model("llama")
    adapter, base = get_adapter(model), model.model.embed_tokens(IDS)
    plain = model(input_ids=IDS, use_cache=False).logits
    for kind in ("patch", "steer", "ablate", "project", "edge-add"):
        job = bench.Hooks(model, adapter, kind, compile=False)
        logits = job(IDS, bench.data(kind, base, 1))[0]
        job.close()
        assert bench.off([logits], [plain]) > 1e-2, kind
    assert torch.equal(model(input_ids=IDS, use_cache=False).logits, plain)          # hooks are gone


def test_a_wrong_result_is_marked(monkeypatch):
    run = Harness.run
    monkeypatch.setattr(Harness, "run", lambda self, *a, **kw: (run(self, *a, **kw)[0] * 1.01, {}))
    model = _model("llama")
    r = bench.bench(model, None, get_adapter(model), {128: IDS}, "steer", "neurolens-eager", ARGS)
    assert not r["ok"]

def test_nan_is_never_right():
    x = torch.ones(3)
    assert not bench.off([x, x * float("nan"), x], [x, x, x]) <= 1.0
