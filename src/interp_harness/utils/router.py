"""Per-layer activation router for J++ fits: unit-normalise -> centre -> PCA -> k-means.
Clustering is by direction, not magnitude. Follows jpp_lens (Apache-2.0); independent code."""
from dataclasses import dataclass

import torch
from interp_harness.utils.kmeans import kmeans

def unit_normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)

def fit_pca(x, dim):
    """(mean (N,), components (N, dim)), components orthonormal, largest variance first."""
    mean = x.mean(0)
    xc = x - mean
    cov = xc.T @ xc / max(x.shape[0] - 1, 1)
    _, evecs = torch.linalg.eigh(cov)          
    return mean, evecs[:, -dim:].flip(1)

@dataclass
class LayerRouter:
    mean: torch.Tensor
    components: torch.Tensor
    centroids: torch.Tensor

    def project(self, x):
        return (unit_normalize(x.float()) - self.mean.to(x.device)) @ self.components.to(x.device)

    def assign(self, x):
        """(P, N) activations -> (P,) cluster index."""
        return torch.cdist(self.project(x), self.centroids.to(x.device)).argmin(1)


def fit_router(acts, n_clusters=8, dim=64, seed=0, iters=100):
    x = unit_normalize(acts.float())
    dim = min(dim, x.shape[1], x.shape[0])
    mean, comps = fit_pca(x, dim)
    centroids, _ = kmeans((x - mean) @ comps, n_clusters, iters=iters, seed=seed)
    return LayerRouter(mean, comps, centroids)