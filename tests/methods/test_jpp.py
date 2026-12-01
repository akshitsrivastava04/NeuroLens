import torch
from interp_harness.core.runtime import Harness
from interp_harness.methods.jlens import fit_jlens
from interp_harness.methods.jpp import combine, fit_centroids, fit_experts, pair_weights
from interp_harness.methods.lenses import top_tokens

PROMPTS = ["The capital of India is", "Water boils at one hundred degrees"]

def test_pair_weighted_experts_equal_plain_jlens(lm):
    tok, model = lm
    h = Harness(model, tok)
    layers, rows = [0, h.n_layers // 2], [0, 7, 42]

    plain = fit_jlens(h, PROMPTS, layers, rows, batch_rows=2)
    centroids = fit_centroids(h, PROMPTS, layers, n_clusters=3)
    experts, pairs = fit_experts(h, PROMPTS, layers, centroids, rows, batch_rows=2)
    mixed = combine(experts, pair_weights(pairs))

    lengths = [tok(p, return_tensors="pt")["input_ids"].shape[1] for p in PROMPTS]
    total_pairs = sum(T * (T + 1) // 2 for T in lengths)
    for l in layers:
        assert int(pairs[l].sum()) == total_pairs                    
        err = (mixed[l] - plain[l]).abs().max()
        assert err <= 1e-4 * plain[l].abs().max(), (l, err.item())


class _FakeTok:
    vocab = ["____", "?!", " cat", " dog"]

    def decode(self, i):
        return self.vocab[i]


def test_readout_filter_skips_non_alnum_tokens():
    logits = torch.tensor([[5.0, 4.0, 3.0, 1.0]])         
    plain = [t for t, _ in top_tokens(_FakeTok(), logits, k=2)]
    filtered = [t for t, _ in top_tokens(_FakeTok(), logits, k=2, filter_readout=True)]
    assert plain == ["____", "?!"]
    assert filtered == [" cat", " dog"]