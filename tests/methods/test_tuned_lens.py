import torch

from interp_harness.core.runtime import Harness
from interp_harness.methods.lenses import logit_lens
from interp_harness.methods.tuned_lens import (TunedLens, lens_kl, load_tuned_lens, save_tuned_lens, train_tuned_lens, tuned_lens,)

TRAIN = [
    "The river runs through the old town, past the market and under three stone bridges.",
    "She opened the window, and the smell of rain filled the small kitchen at once.",
    "Photosynthesis lets plants turn sunlight, water and carbon dioxide into sugar.",
    "The committee met on Tuesday to discuss the budget for the coming school year.",
    "He tuned the guitar slowly, string by string, before the concert began.",
    "Most metals expand when heated and contract again as they cool down.",
]
TEST = [
    "The train left the station late, so the passengers missed their connection.",
    "Bees carry pollen from flower to flower as they collect nectar for the hive.",
]


def test_init_equals_logit_lens(lm):
    tok, model = lm
    h = Harness(model, tok)
    layers = [0, h.n_layers // 2]
    lens = TunedLens(layers, h.hidden).to(h.device)
    _, tuned = tuned_lens(h, lens, TEST[0])
    _, logit = logit_lens(h, TEST[0], layers=layers)
    for l in layers:
        assert torch.allclose(tuned[l], logit[l], atol=1e-5 * logit[l].abs().max().item())


def test_training_lowers_heldout_kl(lm):
    tok, model = lm
    h = Harness(model, tok)
    layers = [2, h.n_layers // 2]
    before = lens_kl(h, TEST, None, layers)
    lens = train_tuned_lens(h, TRAIN, layers, epochs=5, lr=1e-3)
    after = lens_kl(h, TEST, lens, layers)
    for l in layers:
        assert after[l] < before[l], (l, before[l], after[l])


def test_save_load_roundtrip(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    lens = TunedLens([1, 3], h.hidden)
    with torch.no_grad():
        for p in lens.parameters():
            p.normal_(std=0.01)
    save_tuned_lens(lens, tmp_path / "tl.safetensors")
    back = load_tuned_lens(tmp_path / "tl.safetensors")
    assert back.layers == [1, 3]
    for a, b in zip(lens.parameters(), back.parameters()):
        assert torch.equal(a, b)