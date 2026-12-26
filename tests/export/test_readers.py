import json

import pytest
import torch

from neurolens.core.runtime import Harness
from neurolens.export import export
from neurolens.export.mia import NeuroLensAnalyzer
from neurolens.export.vllm_hook import _compact, hidden_state_index
from neurolens.findings import Lens, ProbeAt
from neurolens.methods.jlens import jlens_decode
from neurolens.methods.lenses import logit_lens, top_tokens
from neurolens.methods.probes import Probe
from neurolens.methods.tuned_lens import TunedLens, tuned_lens

PROMPT = "The Eiffel Tower is in the city of"
TOL = 0.02          # in log-probability, so a wrong readout cannot hide behind small probabilities


def _captured(h, cfg_path, padded=False):
    """What vLLM-Hook delivers for this config: block outputs of the stock HF model, layers from 1."""
    want = json.loads(cfg_path.read_text())["hidden_states"]
    blocks, seen = h.adapter.module(h.model, "layers"), {}
    first = lambda o: (o[0] if isinstance(o, tuple) else o)[0].float().cpu()
    handles = [blocks[i - 1].register_forward_hook(lambda m, a, o, i=i: seen.update({i: first(o)}))
               for i in want["layers"]]
    try:
        ids, mask = h._encode(PROMPT)
        with torch.no_grad():
            h.model(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for x in handles:
            x.remove()
    cache = {}
    for i, x in seen.items():
        entry = {"layer_num": i, "hs_mode": want["mode"]}
        if want["mode"] == "last_token":
            entry["hidden_states"] = x[-1:]
        elif padded:                                   # two passes of different length, zero-padded
            a, b = x[:-2], x[-2:]
            entry["hidden_states"] = torch.stack([a, torch.cat([b, torch.zeros(len(a) - 2, x.shape[1])])])
            entry["pass_lens"] = [len(a), 2]
        else:
            entry["hidden_states"] = [x]
        cache[f"model.layers.{i - 1}"] = entry
    return {"hs_cache": cache, "config": {}}


def _same_words(got, ref_logits, k):
    """Same top-k log-probabilities, and the ids point at them (near-ties may swap)."""
    ref = ref_logits.float().cpu().log_softmax(-1)
    top = ref.topk(k).values
    return (torch.allclose(got["probs"].log(), top, atol=TOL, rtol=0)
            and torch.allclose(ref.gather(-1, got["ids"]), top, atol=TOL, rtol=0))


def _lenses(h):
    g = torch.Generator().manual_seed(0)
    layers = [0, h.n_layers // 2]
    J = {l: torch.eye(h.hidden) + 0.02 * torch.randn(h.hidden, h.hidden, generator=g) for l in layers}
    t = TunedLens(layers, h.hidden)
    with torch.no_grad():
        for l in layers:
            t.translators[str(l)].weight.copy_(0.02 * torch.randn(h.hidden, h.hidden, generator=g))
            t.translators[str(l)].bias.copy_(0.1 * torch.randn(h.hidden, generator=g))
    J, t = {l: m.to(h.device) for l, m in J.items()}, t.to(h.device)
    return {"logit": (Lens.logit(layers), logit_lens(h, PROMPT, layers)[1]),
            "jacobian": (Lens.jacobian(J), jlens_decode(h, J, PROMPT)),
            "tuned": (Lens.tuned(t), tuned_lens(h, t, PROMPT)[1])}


@pytest.mark.parametrize("kind", ["logit", "jacobian", "tuned"])
def test_lens_reads_the_same_words(lm, tmp_path, kind):
    tok, model = lm
    h = Harness(model, tok)
    lens, ref = _lenses(h)[kind]
    path = export(lens, tmp_path, kind, h)
    got = NeuroLensAnalyzer().analyze({"config": path, "k": 5}, probes=_captured(h, path))["lens"]
    assert sorted(got) == sorted(ref)
    for l in ref:
        assert _same_words(got[l], ref[l], 5), l


@pytest.mark.parametrize("padded", [False, True])
def test_lens_on_every_token(lm, tmp_path, padded):
    tok, model = lm
    h = Harness(model, tok)
    l = h.n_layers // 2
    path = export(Lens.logit([l]), tmp_path, "all", h, mode="all_tokens")
    got = NeuroLensAnalyzer().analyze({"config": path, "k": 3}, probes=_captured(h, path, padded))["lens"][l]
    T = h._encode(PROMPT)[0].shape[1]
    assert got["ids"].shape == (T, 3)
    for pos in range(T):
        ref = logit_lens(h, PROMPT, [l], position=pos)[1][l]
        assert _same_words({k: v[pos:pos + 1] for k, v in got.items()}, ref, 3), pos


def test_filtered_lens_shows_words_only(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    path = export(Lens.logit([1]), tmp_path, "f", h, filter_readout=True)
    got = NeuroLensAnalyzer().analyze({"config": path, "k": 5}, probes=_captured(h, path))["lens"][1]
    ref = top_tokens(tok, logit_lens(h, PROMPT, [1])[1][1].float().cpu(), k=5, filter_readout=True)
    assert all(any(c.isalnum() for c in tok.decode([i])) for i in got["ids"][0].tolist())
    assert torch.allclose(got["probs"][0].log(), torch.tensor([p for _, p in ref]).log(), atol=TOL, rtol=0)


def test_probe_gives_the_same_answer(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    g = torch.Generator().manual_seed(3)
    site = (h.n_layers // 2, "resid_post")
    x = h.run(PROMPT, taps=[site])[1][site][0, -1].float().cpu()
    probe = Probe(torch.randn(3, h.hidden, generator=g) / x.norm(), torch.randn(3, generator=g))
    path = export(ProbeAt(probe, site, ["a", "b", "c"]), tmp_path, "p", h)
    got = NeuroLensAnalyzer().analyze({"config": path}, probes=_captured(h, path))["probe"]
    assert got["labels"] == ["a", "b", "c"]
    assert torch.allclose(got["probs"][0], probe.logits(x).softmax(-1), atol=1e-3)

    other = export(Lens.logit([0]), tmp_path, "o", h)
    with pytest.raises(ValueError, match="not captured"):
        NeuroLensAnalyzer().analyze({"config": path}, probes=_captured(h, other))


def test_refuses_bad_readers(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    probe = Probe(torch.zeros(2, h.hidden), torch.zeros(2))
    for finding, match in ((Lens({}), "no layers"), (Lens.logit([h.n_layers]), "not in 0"),
                           (Lens.jacobian({0: torch.zeros(3, 3)}), "expected"),
                           (ProbeAt(probe, (0, "mlp_out")), "resid_post"),
                           (ProbeAt(probe, (0, "resid_post"), ["one"]), "1 labels")):
        with pytest.raises(ValueError, match=match):
            export(finding, tmp_path, "x", h)
    assert not list(tmp_path.iterdir())


def test_layer_numbers_and_lossless_weights():
    assert [hidden_state_index(l) for l in (0, 11)] == [1, 12]
    exact, inexact = torch.tensor([0.5, -2.0]), torch.tensor([0.1, 1 / 3])
    assert _compact(exact).dtype == torch.bfloat16 and torch.equal(_compact(exact).float(), exact)
    assert torch.equal(_compact(inexact), inexact)