"""bf16 models: the harness must accept them, match the stock bf16 model, and agree with fp32."""
import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, Gemma2Config, GPT2Config, LlamaConfig

from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness
from neurolens.grad.attribution import attribution_patching
from neurolens.grad.eap import edge_attribution_patching
from neurolens.grad.saliency import input_attribution
from neurolens.methods.dla import direct_logit_attribution
from neurolens.methods.heads import head_dla
from neurolens.methods.jlens import fit_jlens, jlens_decode
from neurolens.methods.lenses import logit_lens
from neurolens.methods.tuned_lens import TunedLens, lens_kl, tuned_lens
from neurolens.validate.causal import direction_check, exact_patching
from neurolens.write.ablate import mean_activation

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
IDS = torch.randint(0, 200, (1, 12), generator=torch.Generator().manual_seed(0))
OTHER = IDS.clone()
OTHER[0, 1] = 7
SITES = [(1, "attn_out"), (2, "mlp_out"), (3, "resid_post")]


def _harness(family, dtype=torch.bfloat16):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(CONFIGS[family], attn_implementation="eager").to(dtype)
    return Harness(model, None, check=False)


def metric(logits):
    return logits[0, -1, 5].float() - logits[0, -1, 9].float()


@pytest.mark.parametrize("family", sorted(CONFIGS))
def test_adapter_check_accepts_bf16_and_still_catches_mistakes(family):
    h = _harness(family)
    h.check_adapter(IDS)
    a = get_adapter(h.model)
    h.adapter, h._programs = replace(a, mlp=a.attn, mlp_post_norm=a.attn_post_norm), {}
    with pytest.raises(ValueError, match="adapter check failed"):
        h.check_adapter(IDS)


@pytest.mark.parametrize("family", sorted(CONFIGS))
def test_eager_is_identical_to_the_stock_bf16_model(family):
    r = report.measure(_harness(family).model, None, IDS, modes=("eager",))
    assert {c: e["eager"] for c, e in r.items() if e} == dict.fromkeys(
        ("forward", "activation", "gradient", "patching", "ablation"), 0.0)


@pytest.mark.parametrize("family", sorted(CONFIGS))
def test_fp32_values_can_be_written_into_a_bf16_model(family):
    h = _harness(family)
    v = torch.randn(32, generator=torch.Generator().manual_seed(1))
    site = (2, "resid_post")
    for edit in ({"adds": {site: (v, None)}}, {"patches": {site: (v, [-1])}}, {"projects": {site: v}}):
        logits, acts = h.run(IDS, taps=[site], **edit)
        assert logits.dtype == acts[site].dtype == torch.bfloat16
        same, _ = h.run(IDS, **{k: {s: (x[0].bfloat16(), x[1]) if isinstance(x, tuple) else x.bfloat16()
                                    for s, x in e.items()} for k, e in edit.items()})
        assert torch.allclose(logits, same, atol=0.05)


def _results(h):
    """One number or tensor per method."""
    lens = TunedLens([1], 32)
    J = fit_jlens(h, [IDS], [1], batch_rows=8)
    scores, _, _ = edge_attribution_patching(h, IDS, OTHER, metric)
    return {
        "atp": torch.stack(list(attribution_patching(h, IDS, OTHER, SITES, metric).values())),
        "exact": torch.stack(list(exact_patching(h, IDS, OTHER, SITES, metric, positions=range(12)).values())),
        "eap": scores.nan_to_num(),
        "saliency": input_attribution(h, IDS, metric)["grad_x_input"],
        "dla": torch.stack(list(direct_logit_attribution(h, IDS, [5]).values())),
        "head_dla": torch.stack(list(head_dla(h, IDS, 5, 9).values())),
        "jlens fit": J[1],
        "jlens": jlens_decode(h, J, IDS)[1],
        "logit lens": logit_lens(h, IDS, [1])[1][1],
        "tuned lens": tuned_lens(h, lens, IDS)[1][1],
        "lens kl": torch.tensor(lens_kl(h, [IDS], layers=[1])[1]),
        "mean": mean_activation(h, [IDS], SITES[0]),
        "direction": torch.tensor(direction_check(h, [IDS], SITES[2], torch.ones(32), metric, n_random=2).effect),
    }


@pytest.mark.parametrize("family", sorted(CONFIGS))
def test_methods_agree_with_fp32(family):
    low, full = _results(_harness(family)), _results(_harness(family, torch.float32))
    for name, want in full.items():
        got = low[name].float()
        assert got.isfinite().all(), name
        floor = 0.02 if name in ("exact", "direction") else 0.0       # differences of two bf16 logits
        assert (got - want).norm() <= 0.15 * want.norm() + floor, (name, (got - want).norm() / want.norm())