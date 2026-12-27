import json

import pytest
import torch
from safetensors.torch import save_file

from neurolens.utils.tokens import first_token
from neurolens.core.runtime import Harness
from neurolens.methods.heads import _logit_dir
from neurolens.methods.transcoders import (
    Transcoder,
    ablate_features,
    feature_dla,
    feature_examples,
    load_transcoder,
    transcoder_features,
    transcoder_quality,
)

PROMPT = "The Eiffel Tower is in the city of"
TEXTS = [PROMPT, "The capital of India is New Delhi", "Water boils at one hundred degrees"]
N = 50

def _random(h, layer, normed_input=True, skip=True, seed=0):
    """A random transcoder, scaled so that about a quarter of its features fire."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    tc = Transcoder(layer, r(h.hidden, N), r(N, h.hidden) * 0.05, r(N), r(h.hidden) * 0.05, None,
                    r(h.hidden, h.hidden) * 1e-3 if skip else None, normed_input)
    pre = _read_hf(h, layer, PROMPT, normed_input)[0].cpu() @ tc.W_enc + tc.b_enc
    pre, k = pre.sort(0).values, 3 * len(pre) // 4
    tc.threshold = ((pre[k - 1] + pre[k]) / 2).clamp_min(0)      # between two tokens, never on one
    for name in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold", "W_skip"):
        v = getattr(tc, name)
        setattr(tc, name, None if v is None else v.to(h.device))
    return tc


def _read_hf(h, layer, prompt, normed_input=True, edit=None):
    """Stock HF with hooks: (MLP input, MLP block output, logits)."""
    a, seen = h.adapter, {}
    block = h.model.get_submodule(f"{a.layers}.{layer}")
    reader = getattr(block, a.mlp if normed_input else a.mlp_norm)

    def write(m, i, o):
        seen["y"] = o[0].float()
        return None if edit is None else edit(seen["x"], o)

    handles = [reader.register_forward_pre_hook(lambda m, i: seen.update(x=i[0][0].float())),
               getattr(block, a.mlp_writer).register_forward_hook(write)]
    try:
        ids, mask = h._encode(prompt)
        with torch.no_grad():
            logits = h.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    finally:
        for x in handles:
            x.remove()
    return seen["x"], seen["y"], logits


def _formula(tc, x):
    """The published formula, one feature at a time."""
    out = torch.zeros(len(x), N, device=x.device)
    for i in range(N):
        pre = (x * tc.W_enc[:, i]).sum(-1) + tc.b_enc[i]
        out[:, i] = torch.where(pre > tc.threshold[i], pre, 0.0)
    return out


def _close(a, b, rtol=1e-3):
    return torch.allclose(a, b, atol=rtol * b.abs().max().item())


@pytest.mark.parametrize("normed_input", [True, False])
def test_features_match_hf_input(lm, normed_input):
    tok, model = lm
    h = Harness(model, tok)
    tc = _random(h, h.n_layers // 2, normed_input)
    ref = _formula(tc, _read_hf(h, tc.layer, PROMPT, normed_input)[0])
    got = transcoder_features(h, tc, PROMPT)
    assert 0 < (ref > 0).float().mean() < 0.6
    assert _close(got, ref, 5e-3)


def test_feature_dla_adds_up_to_mlp_out(lm):
    tok, model = lm
    h = Harness(model, tok)
    good, bad = (first_token(tok, w) for w in (" Paris", " London"))
    tc = _random(h, h.n_layers // 2)
    x, y, _ = _read_hf(h, tc.layer, PROMPT)
    _, last = h.run(PROMPT, taps=[(h.n_layers - 1, "resid_post")])
    d = _logit_dir(h, last, good, bad, -1)
    rest = tc.b_dec + x[-1] @ tc.W_skip
    error = y[-1] - (_formula(tc, x)[-1] @ tc.W_dec + rest)
    total = feature_dla(h, tc, PROMPT, good, bad).sum() + rest @ d + error @ d
    assert abs(total - y[-1] @ d) < 5e-3 * max(1.0, (y[-1] * d).abs().sum().item())


def test_ablation_matches_hf(lm):
    tok, model = lm
    h = Harness(model, tok)
    tc = _random(h, h.n_layers // 2)
    f = transcoder_features(h, tc, PROMPT)
    pick = f[-1].topk(2).indices.tolist()
    ref = _read_hf(h, tc.layer, PROMPT, edit=lambda x, o: o - _formula(tc, x)[:, pick] @ tc.W_dec[pick])[2]
    got = ablate_features(h, tc, PROMPT, pick)
    assert _close(got, ref, 5e-3) and not torch.equal(got, h.run(PROMPT)[0])


def test_quality_matches_hf(lm):
    tok, model = lm
    h = Harness(model, tok)
    tc = _random(h, h.n_layers // 2)
    q = transcoder_quality(h, tc, TEXTS)

    def edit(new):
        def f(x, o):
            o = o.clone()
            o[0, 1:] = new(x)[1:]
            return o
        return f

    recon = lambda x: _formula(tc, x) @ tc.W_dec + tc.b_dec + x @ tc.W_skip
    loss, n, ys, err, active = [0.0] * 3, 0, [], 0.0, 0
    for t in TEXTS:
        ids, _ = h._encode(t)
        for i, e in enumerate([None, edit(recon), edit(torch.zeros_like)]):
            x, y, logits = _read_hf(h, tc.layer, t, edit=e)
            nll = -logits[0, :-1].float().log_softmax(-1).gather(-1, ids[0, 1:, None])
            loss[i] += nll.sum().item()
        n += ids.shape[1] - 1
        ys.append(y[1:])
        err += (y - recon(x))[1:].pow(2).sum().item()
        active += (_formula(tc, x)[1:] > 0).sum().item()
    y = torch.cat(ys)
    for name, value in zip(("loss", "loss_spliced", "loss_zeroed"), loss):
        assert q[name] == pytest.approx(value / n, rel=1e-2), name
    assert q["fvu"] == pytest.approx(err / (y - y.mean(0)).pow(2).sum().item(), rel=1e-2)
    assert q["l0"] == pytest.approx(active / len(y), rel=1e-2)


def test_examples_find_the_strongest_token(lm):
    tok, model = lm
    h = Harness(model, tok)
    tc = _random(h, 0)
    got = feature_examples(h, tc, TEXTS, range(5), k=2)
    for i in range(5):
        ref = []
        for n, t in enumerate(TEXTS):
            v, p = _formula(tc, _read_hf(h, 0, t)[0])[1:, i].max(0)
            if v > 0:
                ref.append((n, p.item() + 1, v.item()))
        ref = sorted(ref, key=lambda r: -r[2])[:2]
        assert [(e["text"], e["pos"]) for e in got[i]] == [r[:2] for r in ref]


def test_loads_both_formats(tmp_path):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)
    enc, dec, be, bd, th, skip, x = r(8, 20), r(20, 8), r(20), r(8), r(20).abs(), r(8, 8), r(5, 8)
    f = (x @ enc + be) * ((x @ enc + be) > th)
    want = f @ dec + bd + x @ skip

    folder = tmp_path / "gemma"
    folder.mkdir()
    save_file({"w_enc": enc, "w_dec": dec, "b_enc": be, "b_dec": bd, "threshold": th,
               "affine_skip_connection": skip}, folder / "params.safetensors")
    (folder / "config.json").write_text(
        json.dumps({"hf_hook_point_in": "model.layers.3.pre_feedforward_layernorm.output"}))
    save_file({"W_enc": enc.T.contiguous(), "W_dec": dec, "b_enc": be, "b_dec": bd,
               "activation_function.threshold": th, "W_skip": skip.T.contiguous()}, tmp_path / "layer_3.safetensors")

    for path in (folder / "params.safetensors", tmp_path / "layer_3.safetensors"):
        tc = load_transcoder(path, 3)
        assert torch.allclose(tc.encode(x), f) and torch.allclose(tc.decode(tc.encode(x), x), want, atol=1e-5)
    with pytest.raises(ValueError, match="layer 4"):
        load_transcoder(folder / "params.safetensors", 4)