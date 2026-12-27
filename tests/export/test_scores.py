import json
from itertools import product

import pytest
import torch
from safetensors.torch import load_file

from neurolens.core.runtime import Harness
from neurolens.export import export
from neurolens.export.mia import NeuroLensAnalyzer
from neurolens.export.vllm_hook import _label, _plain
from neurolens.findings import LayerScores, Report
from neurolens.grad.attribution import attribution_patching, logit_diff
from neurolens.grad.eap import edge_attribution_patching
from neurolens.grad.saliency import input_attribution, integrated_gradients
from neurolens.methods.causal_trace import causal_trace
from neurolens.methods.dla import direct_logit_attribution, logit_diff_attribution
from neurolens.methods.heads import attention_pattern, head_atp_qk
from neurolens.methods.neurons import max_activating, neuron_dla
from neurolens.methods.patchscopes import patchscope
from neurolens.methods.probes import selectivity
from neurolens.methods.transcoders import Transcoder, transcoder_quality
from neurolens.validate.causal import direction_check, exact_patching
from neurolens.validate.steering import side_effects

PROMPT = "The Eiffel Tower is in the city of"


def _pair(tok):
    clean = tok(PROMPT, return_tensors="pt")["input_ids"][0]
    corrupt = clean.clone()
    corrupt[1] = clean[2]
    return clean, corrupt


def _by_hand(scores, k):
    """The k largest absolute scores inside a layer, by brute force: [(label, index, score)]."""
    flat = [(_label(key), list(i), torch.as_tensor(s)[i].item()) for key, s in scores.items()
            if not isinstance(key, str)
            for i in product(*map(range, torch.as_tensor(s).shape))]
    return sorted(flat, key=lambda f: abs(f[2]), reverse=True)[:k]


def test_every_layer_method_exports(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    metric, (clean, corrupt) = logit_diff(5, 9), _pair(tok)
    sites = [(l, s) for l in (0, 1, h.n_layers - 1) for s in ("attn_out", "mlp_out")]
    dla = direct_logit_attribution(h, PROMPT, [5, 9])
    results = {"atp": attribution_patching(h, clean, corrupt, sites, metric), "dla": dla,
               "diff": logit_diff_attribution(dla), "qk": head_atp_qk(h, clean, corrupt, metric, layers=[0, 1]),
               "neurons": neuron_dla(h, PROMPT, 5, 9, layers=[1])}
    for name, r in results.items():
        path = export(LayerScores(r), tmp_path, name, h, k=4)
        cfg, saved = json.loads(path.read_text()), load_file(str(path.with_suffix(".safetensors")))
        want = _by_hand(r, 4)
        got = cfg["neurolens"]["top"]
        assert [abs(t[2]) for t in got] == pytest.approx([abs(t[2]) for t in want]), name
        for label, index, score in got:                               
            assert saved[label].float()[tuple(index)].item() == pytest.approx(score), name
        layers = sorted({int(t[0].split(".")[0]) + 1 for t in got})     
        assert cfg["hidden_states"] == {"layers": layers, "mode": "last_token"}, name
        assert saved.keys() == {_label(key) for key in r}, name


def test_edges_export_both_ends(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    scores, S, R = edge_attribution_patching(h, *_pair(tok), logit_diff(5, 9))
    path = export(LayerScores.edges(scores, S, R), tmp_path, "eap", h, k=3)
    cfg, saved = json.loads(path.read_text()), load_file(str(path.with_suffix(".safetensors")))
    assert len(saved) == int((~scores.isnan()).sum())
    i, j = 1, R.index((1, "mlp_in"))
    assert saved["0.attn_out->1.mlp_in"].item() == pytest.approx(scores[i, j].item())
    ends = [e.split(".") for label, _, _ in cfg["neurolens"]["top"] for e in label.split("->")]
    want = sorted({int(l) + 1 for l, site in ends if site not in ("embed", "readout_in")})
    assert cfg["hidden_states"]["layers"] == want


def test_causal_trace_keeps_its_layers(lm, tmp_path):
    """Traced on some layers only, row i must land on layers[i], not on layer i."""
    tok, model = lm
    h = Harness(model, tok)
    layers = [1, h.n_layers - 1]
    r = causal_trace(h, PROMPT, "Eiffel Tower", 5, sites=("mlp_out",), layers=layers, n_samples=1)
    path = export(LayerScores.trace(r), tmp_path, "trace", h, k=1000)
    saved = load_file(str(path.with_suffix(".safetensors")))
    assert torch.allclose(saved[f"{layers[1]}.mlp_out"].float(), r["effects"]["mlp_out"][1])
    assert json.loads(path.read_text())["hidden_states"]["layers"] == [l + 1 for l in layers]


def test_reports_hold_the_same_numbers(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    metric, T = logit_diff(5, 9), h._encode(PROMPT)[0].shape[1]
    def read(method, r, prompt=None, **kw):
        return json.loads(export(Report(method, r, prompt), tmp_path, "r", h, **kw).read_text())

    r = input_attribution(h, PROMPT, metric)
    got = read("saliency", r, PROMPT)
    assert len(got["tokens"]) == T and "".join(got["tokens"]).endswith("city of")
    assert got["result"]["grad_x_input"] == pytest.approx(r["grad_x_input"].tolist())
    assert got["result"]["saliency"] == pytest.approx(r["saliency"].tolist())

    r = integrated_gradients(h, PROMPT, metric, tol=1e9)
    got = read("integrated_gradients", r, PROMPT)["result"]
    assert got["scores"] == pytest.approx(r["scores"].tolist()) and got["converged"] is r["converged"]

    r = attention_pattern(h, PROMPT, [1])
    assert torch.allclose(torch.tensor(read("attention", r)["result"]["1"]), r[1].float().cpu(), atol=1e-6)

    r = patchscope(h, PROMPT, layers=[1], max_new_tokens=2)
    got = read("patchscopes", r, max_values=100)["result"]["1"]
    assert got["ids"] == r[1]["ids"] and got["logits"]["shape"] == list(r[1]["logits"].shape)

    r = max_activating(h, [PROMPT], [(0, 0)], k=1)
    assert read("max_activating", r)["result"]["0.0"] == r[(0, 0)]
    v = torch.randn(h.hidden, generator=torch.Generator().manual_seed(0)).to(h.device)
    assert read("side_effects", side_effects(h, [PROMPT], (1, "resid_post"), v, n_random=1))["result"]

def test_validation_results_export(lm, tmp_path):
    """Exact patching, direction check, selectivity and transcoder quality."""
    tok, model = lm
    h = Harness(model, tok)
    metric, (clean, corrupt), site = logit_diff(5, 9), _pair(tok), (1, "resid_post")
    r = exact_patching(h, clean, corrupt, [site], metric, positions=[1, len(clean) - 1])
    top = json.loads(export(LayerScores(r), tmp_path, "exact", h).read_text())["neurolens"]["top"]
    assert sorted(t[1] for t in top) == [[1], [len(clean) - 1]]          # untested positions (NaN) stay out
    assert all(t[2] == pytest.approx(r[site][t[1][0]].item()) for t in top)

    def read(method, r):
        return json.loads(export(Report(method, r), tmp_path, "r", h).read_text())["result"]

    g = torch.Generator().manual_seed(0)
    d = torch.randn(h.hidden, generator=g)
    r = direction_check(h, [PROMPT], site, d, metric, n_random=3)
    assert read("direction_check", r) == {"effect": r.effect, "baseline_mean": r.baseline_mean,
                                          "baseline_std": r.baseline_std, "z": r.z, "passed": r.passed}
    x, y = torch.randn(40, 8, generator=g), torch.arange(40) % 2
    r = selectivity(x, y, torch.arange(40) % 10)
    assert read("selectivity", r) == r
    tc = Transcoder(1, torch.randn(h.hidden, 5, generator=g), torch.randn(5, h.hidden, generator=g) * 0.05,
                    torch.zeros(5), torch.zeros(h.hidden))
    for name in ("W_enc", "W_dec", "b_enc", "b_dec"):
        setattr(tc, name, getattr(tc, name).to(h.device))
    r = transcoder_quality(h, tc, [PROMPT])
    assert read("transcoder_quality", r) == r
    

def test_refuses_bad_scores(lm, tmp_path):
    tok, model = lm
    h = Harness(model, tok)
    for finding, error, match in ((LayerScores({"embed": 1.0, (0, "embed"): 2.0}), ValueError, "inside a layer"),
                                  (LayerScores({(h.n_layers, "mlp_out"): 1.0}), ValueError, "not in 0"),
                                  (Report("x", {"f": object()}), TypeError, "can't hold")):
        with pytest.raises(error, match=match):
            export(finding, tmp_path, "x", h)
    assert not list(tmp_path.iterdir())
    path = export(LayerScores({1: 1.0}), tmp_path, "s", h)
    with pytest.raises(ValueError, match="hidden_states analyzer"):
        NeuroLensAnalyzer().analyze({"config": path}, probes={"hs_cache": {}})


def test_top_scores_and_plain_values():
    s = LayerScores({"embed": 99.0, (2, "mlp_out"): torch.tensor([[1.0, -7.0], [0.0, 3.0]]), 0: 5.0,
                     ((0, "embed"), (4, "mlp_in")): -6.0, ((1, "mlp_out"), (5, "readout_in")): 0.5})
    assert s.top(4) == [((2, "mlp_out"), [0, 1], -7.0), (((0, "embed"), (4, "mlp_in")), [], -6.0),
                        (0, [], 5.0), ((2, "mlp_out"), [1, 1], 3.0)]
    assert [s.layers_of(k) for k in s.scores] == [[], [2], [0], [4], [1]]
    x = {(3, "q"): torch.tensor([1.0, float("nan")]), "big": torch.zeros(4, 5), "ok": True, "t": (1, None, "a")}
    assert _plain(x, 10) == {"3.q": [1.0, None], "big": {"omitted": "20 values", "shape": [4, 5]},
                             "ok": True, "t": [1, None, "a"]}