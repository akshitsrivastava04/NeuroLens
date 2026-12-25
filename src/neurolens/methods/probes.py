"""Linear probes: logistic regression on activations, scored on held-out data."""

from dataclasses import dataclass
import warnings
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

def split(x, y, test_frac=0.2, seed=0, groups=None):
    """Random train/test split: (x_train, y_train, x_test, y_test).

    groups: (n,) ids, e.g. token ids; every group goes entirely to one side."""
    g = torch.Generator().manual_seed(seed)
    if groups is None:
        perm = torch.randperm(len(y), generator=g)
        n_test = max(1, int(len(y) * test_frac))
        te, tr = perm[:n_test], perm[n_test:]
    else:
        ids, group = groups.cpu().unique(return_inverse=True)
        n_test = max(1, int(len(ids) * test_frac))
        test_ids = torch.randperm(len(ids), generator=g)[:n_test]
        in_test = torch.isin(group, test_ids)
        te, tr = in_test.nonzero()[:, 0], (~in_test).nonzero()[:, 0]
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

def control_labels(y, types, seed=0):
    """Randome labels, one per word type (Hewitt & Liang, 2019), drawn with y's class frequencies"""
    g = torch.Generator().manual_seed(seed)
    ids, which = types.cpu().unique(return_inverse=True)
    return y.cpu()[torch.randint(len(y), (len(ids),), generator=g)][which].to(y.device)

def selectivity(x, y, types, test_frac=0.2, seed=0, n_controls=5, **probe_kwargs):
    """Accuracy on y minus accuracy on control labels, which can only be learned by memorising types.

    x: (n, hidden) activations, y: (n,) labels, types: (n,) token ids. The control accuracy is the mean
    over n_controls random labelings. Returned next to it:
      majority: test accuracy of always guessing the most common training class
      seen: share of test rows whose type is in the training set; memorising can't work on the rest
      n_types: with few types (about the hidden size or less), a linear probe can memorise them all,
        so a low selectivity says little; test on held-out types instead: split(..., groups=types)
    """
    n_classes = int(y.max()) + 1 
    tr, y_tr, te, y_te = split(torch.arange(len(y)), y, test_frac, seed)

    def score(labels):
        probe = train_probe(x[tr], labels[tr], n_classes=n_classes, **probe_kwargs)
        return probe.accuracy(x[te].float(), labels[te])

    seen = torch.isin(types[te], types[tr]).float().mean().item()

    if seen < 0.5:
        warnings.warn(f"only {seen:.0%} of test rows have a type seen in training: the control task "
                      "can't be memorised, so selectivity is overstated")
    accuracy = score(y)
    controls = torch.tensor([score(control_labels(y, types, seed + i)) for i in range(n_controls)])
    return {
        "accuracy": accuracy,
        "control": controls.mean().item(),
        "control_std": controls.std(correction=0).item(),
        "selectivity": accuracy - controls.mean().item(),
        "majority": (y_te == y_tr.mode().values).float().mean().item(),
        "seen": seen,
        "n_types": len(types.unique()),
    }