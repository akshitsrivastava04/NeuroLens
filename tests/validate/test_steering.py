import pytest
import torch
from torch.distributions import Categorical, kl_divergence 

from neurolens.core.runtime import Harness
from neurolens.grad.attribution import logit_diff
from neurolens.validate.steering import side_effects

TEXTS = ["The capital of India is New Delhi", "Water boils at one hundred degrees at sea level"]
PROMPT = "I went to the new restaurant last night and"

def _setup(lm):
    tok, model =lm 
    h = Harness(model, tok)
    site = (h.n_layers // 2, "resid_post")
    x = h.run(TEXTS[0], taps=[site])[1][site]
    v = torch.randn(h.hidden, generator=torch.Generator().manual_seed(7))
    return h, site, v / v.norm() * x[0, -1].norm().cpu() * 0.5

def _hf(h, layer, v, text):
    """Stock HF (logits, mean next-token loss), adding v to the block's output with a hook."""
    def add(m, i, o):
        return (o[0] + v, *o[1:]) if isinstance(o, tuple) else o + v

    handle = h.model.get_submodule(f"{h.adapter.layers}.{layer}").register_forward_hook(add)
    try:
        ids, mask = h._encode(text)
        out = h.model(input_ids=ids, attention_mask=mask, labels=ids, use_cache=False)
    finally:
        handle.remove()
    return out.logits[0].double(), out.loss.item(), ids.shape[1]


@torch.no_grad()
def test_matches_hf_reference(lm):
    h, site, v = _setup(lm)
    alpha, kl, top1, loss, n = 1.5, 0.0, 0.0, 0.0, 0
    for t in TEXTS:
        base, base_loss, T = _hf(h, site[0], torch.zeros_like(v).to(h.device), t)
        new, new_loss, _ = _hf(h, site[0], alpha * v.to(h.device), t)
        kl += kl_divergence(Categorical(logits=base), Categorical(logits=new)).sum().item()
        top1 += (base.argmax(-1) != new.argmax(-1)).sum().item()
        loss += (new_loss - base_loss) * (T - 1)
        n += T
    r = side_effects(h, TEXTS, site, v, alphas=[alpha], n_random=0)[alpha]
    assert r["kl"] == pytest.approx(kl / n, rel=1e-2, abs=1e-4) and r["kl"] > 0
    assert r["top1_changed"] == pytest.approx(top1 / n)
    assert r["loss_increase"] == pytest.approx(loss / (n - len(TEXTS)), rel=1e-2, abs=1e-3)


def test_zero_strength_has_no_side_effects(lm):
    h, site, v = _setup(lm)
    r = side_effects(h, TEXTS, site, v, alphas=[0.0], n_random=1)[0.0]
    assert all(abs(x) < 1e-5 for x in r.values())


def test_random_baseline_has_the_same_length(lm):
    """Steering with the baseline's own direction, at any length, gives the baseline's numbers."""
    h, site, v = _setup(lm)
    noise = torch.randn(1, h.hidden, generator=torch.Generator().manual_seed(3))[0]
    same = noise / noise.norm() * v.norm()
    r = side_effects(h, TEXTS, site, same, n_random=1, seed=3)[1.0]
    for name in ("kl", "top1_changed", "loss_increase"):
        assert r[name] == pytest.approx(r[name + "_random"], rel=1e-3, abs=1e-5)


def test_effect_is_the_metric_change(lm):
    h, site, v = _setup(lm)
    metric = logit_diff(5, 9)
    r = side_effects(h, TEXTS[:1], site, v, alphas=[1.0, 2.0], n_random=0, metric=metric, prompts=[PROMPT])
    base = metric(h.run(PROMPT)[0])
    for a in (1.0, 2.0):
        ref = metric(h.run(PROMPT, adds={site: (a * v, None)})[0]) - base
        assert r[a]["effect"] == pytest.approx(ref.item(), abs=1e-4)
    with pytest.raises(ValueError, match="together"):
        side_effects(h, TEXTS, site, v, metric=metric)