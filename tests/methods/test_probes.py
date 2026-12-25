import pytest
import torch

from neurolens.core.runtime import Harness
from neurolens.methods.probes import control_labels, selectivity, split, train_probe
from neurolens.read.cache import collect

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

def test_split_by_group_keeps_groups_apart():
    x, y, _ = _data()
    types = torch.randint(100, 150, (len(y),), generator=torch.Generator().manual_seed(2))
    a, _, b, _ = split(types, y, groups=types)
    assert len(a) + len(b) == len(y) and len(b.unique()) == 10
    assert not torch.isin(b, a).any()


def test_control_labels_are_fixed_per_type():
    types = torch.randint(0, 4000, (20000,), generator=torch.Generator().manual_seed(3))
    y = (torch.rand(20000, generator=torch.Generator().manual_seed(4)) < 0.2).long()
    c = control_labels(y, types)
    pairs = torch.stack([types, c]).unique(dim=1)
    assert pairs.shape[1] == len(types.unique())                 
    assert abs(c.float().mean() - 0.2) < 0.03                     
    assert torch.equal(c, control_labels(y, types)) and not torch.equal(c, control_labels(y, types, seed=1))


def test_selectivity_is_high_when_the_label_is_encoded():
    """x carries the label and nothing about the type: the control can only guess."""
    x, y, _ = _data(4000)
    types = torch.randint(0, 200, (len(y),), generator=torch.Generator().manual_seed(5))
    r = selectivity(x, y, types)
    assert r["accuracy"] > 0.95 and abs(r["control"] - 0.5) < 0.1 and r["seen"] == 1.0
    assert r["selectivity"] == pytest.approx(r["accuracy"] - r["control"])


def test_selectivity_is_zero_when_the_probe_only_memorises():
    """x is the type's own one-hot vector and y a function of the type: real task = control task."""
    types = torch.randint(0, HIDDEN, (4000,), generator=torch.Generator().manual_seed(6))
    y = control_labels(torch.randint(0, 2, (4000,)), types, seed=99)
    r = selectivity(torch.eye(HIDDEN)[types], y, types)
    assert r["accuracy"] == 1.0 and r["control"] == 1.0 and r["selectivity"] == 0.0


def test_selectivity_warns_when_types_do_not_repeat():
    x, y, _ = _data()
    with pytest.warns(UserWarning, match="overstated"):
        r = selectivity(x, y, torch.arange(len(y)))
    assert r["seen"] == 0.0


def test_collect_returns_token_ids(lm):
    tok, model = lm
    h = Harness(model, tok)
    prompts = ["The dog chased the cat", "Rain fell all day long in Delhi"]
    r = collect(h, prompts, [(0, "resid_post")], positions=[1, -1])
    want = [tok(p)["input_ids"][i] for p in prompts for i in (1, -1)]
    assert r["token_id"].tolist() == want