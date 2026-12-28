"""A check for cheap findings against the real interventions."""

from dataclasses import dataclass
import torch 

@torch.no_grad()
def exact_patching(h, clean, corrupt, sites, metric, positions=None):
    """Exact effect of patching each site and position fromclean into corrupt.
     Returns {site: (seq,) tensor} of metric(patched) - metric(corrupt)"""

    _, clean_acts = h.run(clean, taps=sites)
    base_logits, _ = h.run(corrupt)
    base = metric(base_logits)

    seq = clean_acts[sites[0]].shape[1]
    positions = list(range(seq) if positions is None else positions)
    out = {}

    for s in sites:
        eff = torch.full((seq,), float("nan"), device=h.device)
        for p in positions:
            logits, _ = h.run(corrupt, patches={s: (clean_acts[s], [p])})
            eff[p] = metric(logits) - base
        out[s] = eff
    return out

def _pearson(x, y):
    """Pearson correlation of two 1D tensors"""
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm() + 1e-12))

def _ranks(x):
    return x.argsort().argsort().float()

def agreement(estimate, exact):
    """Compare two {site: (seq,)} score dicts over every tested entry."""
    a = torch.cat([estimate[s] for s in exact]).float().cpu()
    b = torch.cat([exact[s] for s in exact]).float().cpu()
    keep = torch.isfinite(a) & torch.isfinite(b) & ~((a == 0) & (b == 0))
    a, b = a[keep], b[keep]
    nonzero = b.abs() > 1e-6
    return {
        "pearson": _pearson(a, b),
        "spearman": _pearson(_ranks(a), _ranks(b)),
        "sign_agreement": float(((a[nonzero] > 0) == (b[nonzero] > 0)).float().mean()),
        "n": int(a.numel()),
    }


@dataclass
class CausalReport:
    effect: float
    baseline_mean: float 
    baseline_std: float
    z: float
    passed: bool

def project_out(act, direction):
    """Remove the component of `act` along `direction` (last dimension)."""
    x, d = act.float(), direction.float().to(act.device)
    d = d / d.norm()
    return (x - (x @ d).unsqueeze(-1) * d).to(act.dtype)

@torch.no_grad()
def direction_check(h, prompts, site, direction, metric, n_random=20, z_threshold=3.0, seed=0):
    """Check if the `direction` causally used at `site`, beyond what removing any direction does """

    def mean_drop(d):
        drops = []
        for p in prompts:
            base_logits, acts = h.run(p, taps=[site])
            ablated = project_out(acts[site], d.to(h.device))
            logits, _ = h.run(p, patches={site: (ablated, None)})
            drops.append(float(metric(base_logits) - metric(logits)))
        return sum(drops) / len(drops)

    effect = mean_drop(direction)
    g = torch.Generator().manual_seed(seed)
    baseline = torch.tensor(
        [mean_drop(torch.randn(h.hidden, generator=g)) for _ in range(n_random)],
    )
    mu, sd = float(baseline.mean()), float(baseline.std())
    z = (effect - mu) / (sd + 1e-12)
    return CausalReport(effect, mu, sd, z, z >= z_threshold)
