"""Findings: results labelled with what they are, so `export` knows which files to write."""

from dataclasses import dataclass
import torch 

class HeadScores(dict):
    """{layer: (heads,)}: one score per attention head. A plain dict with a name."""

    def top(self, k=10):
        """[(layer, head, score)] with the largest absolute score, largest first."""
        found = [(l, i, v) for l, s in self.items() for i, v in enumerate(s.tolist())]
        return sorted(found, key=lambda f: abs(f[2]), reverse=True)[:k]

@dataclass
class Steering: 
    """Add alpha * vector at a site: what `steer(h, prompt, site, vector, alpha)` does."""
    vector: torch.Tensor
    site: tuple
    alpha: float = 1.0

@dataclass
class Ablation:
    """Remove `direction` at `sites`: what `directional_ablate(h, prompt, direction, sites)` does."""
    direction: torch.Tensor
    sites: list



@dataclass
class Lens:
    """Read resid_post as words: unembed(norm(A x + b)) with one (A, b) per layer; None = identity / zero."""
    maps: dict

    @classmethod
    def logit(cls, layers):
        return cls({l: (None, None) for l in layers})

    @classmethod
    def jacobian(cls, J):
        """From {layer: J}: a J-lens, an R-lens, or a J++ lens after `combine`."""
        return cls({l: (m, None) for l, m in J.items()})

    @classmethod
    def tuned(cls, lens):
        """From a trained TunedLens."""
        out = {}
        for l in lens.layers:
            t = lens.translators[str(l)]
            out[l] = (t.weight.detach() + torch.eye(len(t.bias), device=t.bias.device), t.bias.detach())
        return cls(out)


@dataclass
class ProbeAt:
    """A trained Probe and the site its activations came from; labels name its classes."""
    probe: object
    site: tuple
    labels: list | None = None