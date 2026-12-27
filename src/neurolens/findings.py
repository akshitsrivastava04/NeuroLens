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



@dataclass
class LayerScores:
    """Scores that live in layers: {key: number or tensor}, as most methods return them.

    A key is a layer, (layer, name), a pair of those for an edge, or a string for parts outside
    every layer. Fits attribution_patching, direct_logit_attribution, neuron_dla, head_atp_qk, ...
    """
    scores: dict

    @classmethod
    def edges(cls, scores, senders, receivers):
        """From edge_attribution_patching: LayerScores.edges(*result). Non-causal pairs (NaN) are left out."""
        return cls({(u, v): scores[i, j] for i, u in enumerate(senders) for j, v in enumerate(receivers)
                    if not scores[i, j].isnan()})

    @classmethod
    def trace(cls, result):
        """From causal_trace: one row of scores (a value per position) for each layer and site."""
        return cls({(l, s): grid[i] for s, grid in result["effects"].items() for i, l in enumerate(result["layers"])})

    @staticmethod
    def layers_of(key):
        """The layers a key lies in; none for the embedding, the readout and named extras."""
        if isinstance(key, int):
            return [key]
        if isinstance(key, str) or key[1] in ("embed", "readout_in"):
            return []
        if isinstance(key[0], tuple):
            return sorted({l for end in key for l in LayerScores.layers_of(end)})
        return [key[0]]

    def top(self, k=10):
        """[(key, index, score)]: the k largest absolute scores that lie in a layer, largest first."""
        found = []
        for key, s in self.scores.items():
            if self.layers_of(key):
                s = torch.as_tensor(s).detach().float().cpu()
                flat = s.flatten()
                tested = flat.isfinite().nonzero()[:, 0]          
                best = tested[flat[tested].abs().topk(min(k, len(tested))).indices]
                found += [(key, [int(i) for i in torch.unravel_index(b, s.shape)], flat[b].item()) for b in best]
        return sorted(found, key=lambda f: abs(f[2]), reverse=True)[:k]


@dataclass
class Report:
    """A result with nothing to serve: any method's return value, and the prompt it is about."""
    method: str
    result: object
    prompt: object = None