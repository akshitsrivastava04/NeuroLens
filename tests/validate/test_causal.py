import math
import torch
from interp_harness.core.runtime import Harness
from interp_harness.grad.attribution import attribution_patching, logit_diff
from interp_harness.validate.causal import (
    agreement, direction_check, exact_patching, project_out,
)
from tests.conftest import ATOL

CLEAN, CORRUPT = "The capital of India is", "The capital of Spain is"

def _setup(lm):
    tok, model = lm 
    h = Harness(model, tok)
    good = tok.encode(" New", add_special_tokens=False)[0]
    bad = tok.encode(" Madrid", add_special_tokens=False)[0]
    return tok, h, logit_diff(good, bad)

def test_exact_patching_zero_on_shared_prefix(lm):
    tok, h, metric = _setup(lm)
    site = (h.n_layers // 2, "resid_post")
    eff = exact_patching(h, CLEAN, CORRUPT, [site], metric)[site]
    c = tok(CLEAN, return_tensors="pt")["input_ids"][0]
    x = tok(CORRUPT, return_tensors="pt")["input_ids"][0]
    first_diff = (c != x).nonzero()[0].item()
    assert eff[:first_diff].abs().max() < ATOL

def test_last_layer_last_position_patch_is_full_effect(lm):
    _, h, metric = _setup(lm)
    site = (h.n_layers - 1, "resid_post")
    eff = exact_patching(h, CLEAN, CORRUPT, [site], metric, positions=[-1])[site]
    clean_logits, _ = h.run(CLEAN)
    corrupt_logits, _ = h.run(CORRUPT)
    full = metric(clean_logits) - metric(corrupt_logits)
    assert abs(eff[-1] - full) < ATOL


def test_agreement_math():
    x = {("a", 0): torch.tensor([1.0, -2.0, 3.0, 0.5])}
    same = agreement(x, x)
    assert abs(same["pearson"] - 1) < 1e-6 and abs(same["spearman"] - 1) < 1e-6
    assert same["sign_agreement"] == 1.0
    flipped = agreement({k: -v for k, v in x.items()}, x)
    assert abs(flipped["pearson"] + 1) < 1e-6 and flipped["sign_agreement"] == 0.0

def test_project_out_removes_only_that_component():
    torch.manual_seed(0)
    act, d = torch.randn(1, 4, 16), torch.randn(16)
    out = project_out(act, d)
    d_hat = d / d.norm()
    assert (out @ d_hat).abs().max() < 1e-5                     
    other = torch.randn(16)
    other -= (other @ d_hat) * d_hat                             
    assert ((out - act) @ other).abs().max() < 1e-5 

def test_atp_vs_exact_report(lm):
    _, h, metric = _setup(lm)
    sites = [(i, "resid_post") for i in range(h.n_layers)]
    atp = attribution_patching(h, CLEAN, CORRUPT, sites, metric)
    exact = exact_patching(h, CLEAN, CORRUPT, sites, metric)
    report = agreement(atp, exact)
    print("AtP vs exact:", report)
    assert report["n"] > 0 and all(math.isfinite(v) for v in report.values())

def test_direction_check_report_is_reproducible(lm):
    _, h, metric = _setup(lm)
    site = (h.n_layers // 2, "resid_post")
    d = torch.randn(h.hidden, generator=torch.Generator().manual_seed(1))
    r1 = direction_check(h, [CLEAN], site, d, metric, n_random=3)
    r2 = direction_check(h, [CLEAN], site, d, metric, n_random=3)
    assert r1 == r2 and isinstance(r1.passed, bool)