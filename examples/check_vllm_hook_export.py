"""Export a finding, serve it in vLLM-Hook, and check it does what it did in NeuroLens.

Run from a vLLM-Hook checkout with NeuroLens and vLLM installed, one kind at a time:

    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    python path/to/check_vllm_hook_export.py steer      # also: ablate, heads, lens, probe, layers

steer and ablate compare greedy continuations token by token; heads compares the attention
of the exported heads; lens and probe compare probabilities. Both sides run in float32.
layers compares the hidden states of the layers with the largest direct logit attribution.
lens uses the logit lens, or a J-lens / J++ lens saved with save_jlens if you pass --jlens.
"""
import argparse
from pathlib import Path

POS = ["I love this, it is wonderful.", "What a great and happy day.", "This is excellent news."]
NEG = ["I hate this, it is awful.", "What a terrible and sad day.", "This is dreadful news."]


def in_neurolens(args):
    """Export the finding; return (config path, what vLLM-Hook should reproduce)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neurolens.utils.tokens import first_token
    from neurolens.core.runtime import Harness
    from neurolens.export import export
    from neurolens.findings import Ablation, LayerScores, Lens, ProbeAt, Steering
    from neurolens.methods.dla import direct_logit_attribution, logit_diff_attribution
    from neurolens.methods.heads import attention_pattern, head_dla
    from neurolens.methods.jlens import jlens_decode, load_jlens
    from neurolens.methods.lenses import logit_lens
    from neurolens.methods.probes import train_probe
    from neurolens.write.steer import diff_of_means
    tok = AutoTokenizer.from_pretrained(args.model)
    h = Harness(AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval(), tok)
    out = Path(args.out).resolve()

    if args.kind == "heads":
        good, bad = (first_token(tok, w) for w in (" great", " terrible"))
        scores = head_dla(h, args.prompt, good, bad)
        top = scores.top(args.k)
        pattern = attention_pattern(h, args.prompt, sorted({l for l, _, _ in top}))
        return export(scores, out, args.kind, h, k=args.k), {(l, i): pattern[l][i, -1] for l, i, _ in top}

    if args.kind == "layers":
        good, bad = (first_token(tok, w) for w in (" great", " terrible"))
        scores = LayerScores(logit_diff_attribution(direct_logit_attribution(h, args.prompt, [good, bad])))
        sites = [(l, "resid_post") for l in sorted({l for key, _, _ in scores.top(args.k) for l in scores.layers_of(key)})]
        acts = h.run(args.prompt, taps=sites)[1]
        return export(scores, out, args.kind, h, k=args.k), {s[0]: acts[s][0, -1] for s in sites}
    
    if args.kind == "lens":
        J = load_jlens(args.jlens) if args.jlens else None
        layers = sorted(J) if J else [h.n_layers // 2, 3 * h.n_layers // 4, h.n_layers - 1]
        lens = Lens.jacobian(J) if J else Lens.logit(layers)
        logits = jlens_decode(h, J, args.prompt) if J else logit_lens(h, args.prompt, layers)[1]
        return export(lens, out, args.kind, h), {l: x[0].softmax(-1) for l, x in logits.items()}

    site = (h.n_layers // 2, "resid_post")
    if args.kind == "probe":
        last = lambda p: h.run(p, taps=[site])[1][site][0, -1]
        probe = train_probe(torch.stack([last(p) for p in NEG + POS]), torch.tensor([0] * len(NEG) + [1] * len(POS)))
        cfg = export(ProbeAt(probe, site, ["negative", "positive"]), out, args.kind, h)
        return cfg, probe.logits(last(args.prompt)).softmax(-1)
    
    v = diff_of_means(h, POS, NEG, site)

    if args.kind == "steer":
        finding, edit = Steering(v, site, args.alpha), {"adds": {site: (args.alpha * v, None)}}
    else:
        sites = [(l, "resid_post") for l in range(h.n_layers // 2, h.n_layers)]
        finding, edit = Ablation(v, sites), {"projects": {s: v for s in sites}}
    ids = h._encode(args.prompt)[0][0]
    n = len(ids)
    for _ in range(args.max_tokens):
        ids = torch.cat([ids, h.run(ids, **edit)[0][0, -1:].argmax(-1)])
    return export(finding, out, args.kind, h), ids[n:].tolist()

def read_in_vllm_hook(args, cfg):
    """Capture hidden states and read them with the NeuroLens analyzer."""
    import neurolens.export.mia  # noqa: F401  (registers the analyzer "neurolens")
    from mia import MiaLLM
    from vllm import SamplingParams

    llm = MiaLLM(model=args.model, worker_name="capture_hs", analyzer_name="neurolens", config_file=str(cfg),
                 enforce_eager=True, dtype="float32", max_model_len=512, gpu_memory_utilization=0.7)
    out = llm.generate(args.prompt, SamplingParams(temperature=0.0, max_tokens=1))[0]
    return llm.analyze(analyzer_spec={"config": str(cfg), "k": args.k}, probes=out.probes), llm.llm.get_tokenizer()

def layers_in_vllm_hook(args, cfg):
    """{layer: hidden state of the last prompt token}, captured from the exported config."""
    from mia import MiaLLM
    from vllm import SamplingParams

    llm = MiaLLM(model=args.model, worker_name="capture_hs", analyzer_name="hidden_states", config_file=str(cfg),
                 enforce_eager=True, dtype="float32", max_model_len=512, gpu_memory_utilization=0.7)
    out = llm.generate(args.prompt, SamplingParams(temperature=0.0, max_tokens=1))[0]
    states = llm.analyze(probes=out.probes)["hidden_states"]
    return {int(name.split(".")[-1]): rows[0].reshape(-1) for name, rows in states.items()}

def compare_reading(args, ours, got, tok):
    if args.kind == "probe":
        probs = got["probe"]["probs"][0]
        print("\n" + ", ".join(f"{n}: {p:.3f}" for n, p in zip(got["probe"]["labels"], probs.tolist())))
        return (probs - ours.cpu()).abs().max().item()
    assert ours.keys() == got["lens"].keys(), (sorted(ours), sorted(got["lens"]))
    worst = 0.0
    for l, p in ours.items():
        ids, probs = got["lens"][l]["ids"][0], got["lens"][l]["probs"][0]
        print(f"layer {l:2d}: {[tok.decode([i]) for i in ids.tolist()]}")
        p = p.float().cpu()
        worst = max(worst, (p[ids] - probs).abs().max().item(), (p.topk(len(ids)).values - probs).abs().max().item())
    return worst

def in_vllm_hook(args, cfg):
    from mia import MiaLLM
    from vllm import SamplingParams

    heads = args.kind == "heads"
    llm = MiaLLM(model=args.model, worker_name="capture_qk" if heads else "steer",
                 analyzer_name="attn_tracker" if heads else None, config_file=str(cfg),
                 enforce_eager=True, dtype="float32", max_model_len=512, gpu_memory_utilization=0.7)
    sp = SamplingParams(temperature=0.0, max_tokens=1 if heads else args.max_tokens, ignore_eos=True)
    out = llm.generate(args.prompt, sp)[0]
    if heads:
        layers = llm.analyzer.compute_attention_from_qk(probes=out.probes)[0].values()
        return {(x["layer_index"], i): row for x in layers for i, row in zip(x["head_indices"], x["attention"])}
    plain = llm.generate(args.prompt, sp, use_hook=False)[0].outputs[0]
    print("\nunchanged :", repr(plain.text))
    print("vLLM-Hook :", repr(out.outputs[0].text))
    return list(out.outputs[0].token_ids)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("kind", choices=["steer", "ablate", "heads", "lens", "probe", "layers"])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--prompt", default="I went to the new restaurant last night and")
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--jlens", help="a lens saved with save_jlens; default: the logit lens")
    p.add_argument("--max-tokens", type=int, default=20)
    p.add_argument("--out", default="export")
    args = p.parse_args()

    cfg, ours = in_neurolens(args)

    if args.kind == "layers":
        theirs = layers_in_vllm_hook(args, cfg)
        assert ours.keys() == theirs.keys(), (sorted(ours), sorted(theirs))
        worst = max(((ours[l].cpu() - theirs[l].float().cpu()).norm() / ours[l].norm().cpu()).item() for l in ours)
        print(f"\nlayers {sorted(ours)}\nlargest relative difference: {worst:.1e}\nmatch: {worst < 1e-2}")
        return
    
    if args.kind in ("lens", "probe"):
        worst = compare_reading(args, ours, *read_in_vllm_hook(args, cfg))
        print(f"largest probability difference: {worst:.1e}\nmatch: {worst < 5e-3}")
        return
    
    theirs = in_vllm_hook(args, cfg)
    if args.kind == "heads":
        assert ours.keys() == theirs.keys(), (sorted(ours), sorted(theirs))
        worst = max((ours[i].cpu() - theirs[i].float().cpu()).abs().max().item() for i in ours)
        print(f"\nheads {sorted(ours)}\nlargest attention difference: {worst:.1e}\nmatch: {worst < 1e-3}")
    else:
        same = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), len(ours))
        print(f"identical tokens: {same} of {len(ours)}\nmatch: {ours == theirs}")


if __name__ == "__main__":
    main()