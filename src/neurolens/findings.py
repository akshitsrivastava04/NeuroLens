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

    