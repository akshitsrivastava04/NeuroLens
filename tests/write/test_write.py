import torch
from interp_harness.core.runtime import Harness
from interp_harness.write.ablate import mean_activation, resample_ablate, zero_ablate
from interp_harness.write.steer import steer
from tests.conftest import ATOL

CLEAN, CORRUPT = "The capital of India is", "The capital of Spain is"

def _setup(lm):
    tok, model = lm 
    h = Harness(model, tok)
    return h, (h.n_layers // 2, "resid_post")

def test_zero_steer_is_identity(lm):
    h, site = _setup(lm)
    base, _ = h.run(CLEAN)
    steered = steer(h, CLEAN, site, torch.zeros(h.hidden))
    assert (steered - base).abs().max() < ATOL

def test_steer_by_exact_difference_gives_clean(lm):
    h, site = _setup(lm)
    clean_logits, c = h.run(CLEAN, taps=[site])
    _, x = h.run(CORRUPT, taps=[site])
    steered = steer(h, CORRUPT, site, c[site] - x[site])
    assert (steered - clean_logits).abs().max() < ATOL

def test_resample_from_self_is_identity(lm):
    h, site = _setup(lm)
    base, _ = h.run(CLEAN)
    assert (resample_ablate(h, CLEAN, site, CLEAN) - base).abs().max() < ATOL


def test_zero_ablation_changes_output(lm):
    h, site = _setup(lm)
    base, _ = h.run(CLEAN)
    assert (zero_ablate(h, CLEAN, site) - base).abs().max() > 1e-2


def test_mean_activation_shape(lm):
    h, site = _setup(lm)
    mean = mean_activation(h, [CLEAN, CORRUPT, "Hello there"], site)
    assert mean.shape == (h.hidden,)