"""Export a finding, serve it in vLLM-Hook, and check it does what it did in NeuroLens.

Run from a vLLM-Hook checkout with NeuroLens and vLLM installed, one kind at a time:

    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    python path/to/check_vllm_hook_export.py steer      # also: ablate, heads

steer and ablate compare greedy continuations token by token; heads compares the attention
of the exported heads. Both sides run in float32.
"""
import argparse
from pathlib import Path

POS = ["I love this, it is wonderful.", "What a great and happy day.", "This is excellent news."]
NEG = ["I hate this, it is awful.", "What a terrible and sad day.", "This is dreadful news."]


def in_neurolens(args):
    """Export the finding; return (config path, what vLLM-Hook should reproduce)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from neurolens.core.runtime import Harness
    from neurolens.export import export
    from neurolens.findings import Ablation, Steering
    from neurolens.methods.heads import attention_pattern, head_dla
    from neurolens.write.steer import diff_of_means

    tok = AutoTokenizer.from_pretrained(args.model)
    h = Harness(AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval(), tok)
    out = Path(args.out).resolve()

    if args.kind == "heads":
        good, bad = (tok.encode(w, add_special_tokens=False)[0] for w in (" great", " terrible"))
        scores = head_dla(h, args.prompt, good, bad)
        top = scores.top(args.k)
        pattern = attention_pattern(h, args.prompt, sorted({l for l, _, _ in top}))
        return export(scores, out, args.kind, h, k=args.k), {(l, i): pattern[l][i, -1] for l, i, _ in top}

    site = (h.n_layers // 2, "resid_post")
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
    p.add_argument("kind", choices=["steer", "ablate", "heads"])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--prompt", default="I went to the new restaurant last night and")
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=20)
    p.add_argument("--out", default="export")
    args = p.parse_args()

    cfg, ours = in_neurolens(args)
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