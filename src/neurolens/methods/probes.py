"""Linear probes: logistic regression on activations, scored on held-out data."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

@dataclass
class Probe: 
    weight: torch.Tensor 
    bias: torch.Tensor 

    def logits(self, x): 
        return x @ self.weight.T + self.bias

    def predict(self, x): 
        return self.logits(x).argmax(-1)

    def accuracy(self, x, y):
        return (self.predict(x) == y).float().mean().item()

    def direction(self): 
        """Unit vector pointing from class 0 to class 1 (binary probes)"""
        assert self.weight.shape[0] == 2, "direction() is defined for binary probes"
        d = self.weight[1] - self.weight[0]
        return d / d.norm()

def split(x, y, test_frac=0.2, seed=0):
    """Random train/test split: (x_train, y_train, x_test, y_test)"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    n_test = max(1, int(len(y) * test_frac))
    te, tr = perm[:n_test], perm[n_test:]
    return x[tr], y[tr], x[te], y[te]

def train_probe(x, y, n_classes=None, l2=1e-3, max_iter=200):
    """Fit softmax regression on standardised x; return a Probe"""
    x, y = x.float(), y.long()
    C = n_classes or int(y.max()) + 1
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x-mu) / sd 

    W = torch.zeros(C, x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(C, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z @ W.T + b, y) + l2 * W.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)

    W, b = W.detach(), b.detach()
    return Probe(weight=W / sd, bias=b - (W * mu / sd).sum(-1))
