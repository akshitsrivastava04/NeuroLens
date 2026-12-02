import torch

from interp_harness.methods.probes import split, train_probe

HIDDEN = 64


def _data(n=1000, seed=0, scale=None):
    """Two classes separated along a known unit direction, with per-feature scales."""
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(HIDDEN, generator=g)
    d /= d.norm()
    y = torch.randint(0, 2, (n,), generator=g)
    x = torch.randn(n, HIDDEN, generator=g) + (2 * y - 1)[:, None] * 3.0 * d
    if scale is not None:
        x = x * scale + 5.0                                 
    return x, y, d


def test_learns_separable_data():
    x, y, d = _data()
    xtr, ytr, xte, yte = split(x, y)
    probe = train_probe(xtr, ytr)
    assert probe.accuracy(xte, yte) > 0.95
    assert torch.dot(probe.direction(), d) > 0.9             


def test_raw_space_mapping_is_exact():
    scale = torch.linspace(0.1, 10, HIDDEN)
    x, y, _ = _data(scale=scale)
    probe = train_probe(x, y)
    mu, sd = x.mean(0), x.std(0)
    probe_z = train_probe((x - mu) / sd, y)
    assert torch.equal(probe.predict(x), probe_z.predict((x - mu) / sd))


def test_random_labels_do_not_generalise():
    x, _, _ = _data()
    y = torch.randint(0, 2, (len(x),), generator=torch.Generator().manual_seed(1))
    xtr, ytr, xte, yte = split(x, y)
    acc = train_probe(xtr, ytr).accuracy(xte, yte)
    assert acc < 0.7                                         