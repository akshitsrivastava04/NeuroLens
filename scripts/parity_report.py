"""Measure how closely NeuroLens reproduces the stock Hugging Face model, eager and compiled.

    python scripts/parity_report.py Qwen/Qwen2.5-0.5B-Instruct     # one model
    python scripts/parity_report.py --merge other.json             # add results measured on another machine

Every number is a largest error: max |NeuroLens - reference| / max |reference|, over every token, layer and
site checked. The reference is the stock model with ordinary forward hooks and autograd. Results go to
docs/parity.json and the table in docs/parity.md is rewritten from it.
"""
import argparse
import json
import platform
import time
from operator import attrgetter
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import neurolens
from neurolens.core.runtime import Harness

DOCS = Path(__file__).resolve().parents[1] / "docs"
TOLERANCE = {"forward": 1e-4, "activation": 1e-4, "gradient": 1e-3, "patching": 1e-4, "ablation": 1e-4,
             "compilation": 1e-3}
WHAT = {"forward": "logits, for 3 prompt lengths",
        "activation": "`resid_post`, `attn_out`, `mlp_out`, `mlp_act` and `attn_z` at every layer",
        "gradient": "gradient of a logit difference at `resid_post`, `attn_out` and `mlp_out`, every layer",
        "patching": "logits after patching another prompt's activation in at the last token",
        "ablation": "logits after setting `attn_out` or `mlp_out` to zero",
        "compilation": "compiled NeuroLens against eager NeuroLens: logits, activations and gradients"}
SITES = ("resid_post", "attn_out", "mlp_out")
TEXT = ("The Eiffel Tower is in the city of Paris, and the Colosseum is in Rome. Water boils at one hundred "
        "degrees, and the capital of India is New Delhi. When Mary and John went to the store, John gave a drink to")

def limit(check, dtype="float32"):
    """The tolerance for a check; in bf16 and fp16, at least a few rounding steps."""
    eps = torch.finfo(getattr(torch, dtype)).eps
    return TOLERANCE[check] if dtype == "float32" else max(TOLERANCE[check], 10 * eps)

def error(got, want):
    """Largest absolute difference, relative to the largest reference value."""
    return ((got - want).abs().max() / want.abs().max()).item()


def stock(model, adapter, ids, edits=None, record=(), deltas=None):
    """The stock model with forward hooks: (logits, {site: activation}).

    edits: {site: (value, positions)} to write in. deltas: {site: zeros} to add, for gradients."""
    layers, seen, handles = adapter.module(model, "layers"), {}, []
    edits, deltas = edits or {}, deltas or {}

    def writer(site):
        def hook(module, args, out):
            x = out[0] if isinstance(out, tuple) else out
            if site in edits:
                value, positions = edits[site]
                x = x.clone()
                x[:, positions] = value[:, positions]
            if site in deltas:
                x = x + deltas[site]
            seen[site] = x
            return (x, *out[1:]) if isinstance(out, tuple) else x
        return hook

    def reader(site):
        def hook(module, args):
            x = args[0]
            if site[1] == "attn_z":                             
                x = x.view(*x.shape[:2], model.config.num_attention_heads, -1).transpose(1, 2)
            seen[site] = x
        return hook

    paths = {"attn_out": adapter.attn_writer, "mlp_out": adapter.mlp_writer,
             "attn_z": f"{adapter.attn}.{adapter.attn_o}", "mlp_act": f"{adapter.mlp}.{adapter.mlp_down}"}
    try:
        for site in {*edits, *deltas, *record}:
            block = layers[site[0]]
            module = block if site[1] == "resid_post" else attrgetter(paths[site[1]])(block)
            reads = site[1] in ("attn_z", "mlp_act")
            handles.append(module.register_forward_pre_hook(reader(site)) if reads
                           else module.register_forward_hook(writer(site)))
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    finally:
        for h in handles:
            h.remove()
    return logits, seen


def measure(model, tok, text=TEXT, modes=("eager", "compiled")):
    """{check: {mode: error}} for one model. tok may be None if text is a tensor of token ids."""
    ids = text if torch.is_tensor(text) else tok(text, return_tensors="pt")["input_ids"]
    ids = ids.to(next(model.parameters()).device)
    T = min(12, ids.shape[1])
    short, other = ids[:, :T], ids[:, :T].clone()
    other[0, 1] = short[0, 2]                                    
    lengths = sorted({5, T, ids.shape[1]})
    results, kept = {c: {} for c in TOLERANCE}, {}

    for mode in modes:
        h = Harness(model, tok, compile=mode == "compiled", check=False)
        a, L = h.adapter, h.n_layers
        with torch.no_grad():
            refs = {n: stock(model, a, ids[:, :n])[0] for n in lengths}
        results["forward"][mode] = max(error(h.run(ids[:, :n])[0], refs[n]) for n in lengths)

        everywhere = [(l, s) for l in range(L) for s in (*SITES, "mlp_act", "attn_z")]
        with torch.no_grad():
            _, want = stock(model, a, short, record=everywhere)
        logits, acts = h.run(short, taps=everywhere)
        results["activation"][mode] = max(error(acts[s], want[s]) for s in everywhere)

        best, second = refs[T][0, -1].topk(2).indices.tolist()
        def metric(x):
            return x[0, -1, best] - x[0, -1, second]
        sites = [(l, s) for l in range(L) for s in SITES]
        zeros = {s: torch.zeros_like(want[s], requires_grad=True) for s in sites}
        ref_logits, _ = stock(model, a, short, deltas=zeros)
        ref_grads = dict(zip(sites, torch.autograd.grad(metric(ref_logits), list(zeros.values()))))
        _, _, grads = h.run_with_grad(short, sites, metric)
        results["gradient"][mode] = max(error(grads[s], ref_grads[s]) for s in sites)

        # each site is its own compiled program, so compiled mode checks one of each kind
        spread = sites if mode == "eager" else [(L // 4, "attn_out"), (L // 2, "mlp_out"), (3 * L // 4, "resid_post")]
        with torch.no_grad():
            _, donor = stock(model, a, other, record=spread)
            errors = {"patching": [], "ablation": []}
            for s in spread:
                for check, value, positions in (("patching", donor[s], [T - 1]),
                                                ("ablation", torch.zeros_like(donor[s]), None)):
                    if check == "ablation" and s[1] == "resid_post":
                        continue
                    where = slice(None) if positions is None else positions
                    ref, _ = stock(model, a, short, edits={s: (value, where)})
                    errors[check].append(error(h.run(short, patches={s: (value, positions)})[0], ref))
        for check, e in errors.items():
            results[check][mode] = max(e)
        kept[mode] = [logits, *acts.values(), *grads.values()]
    if len(kept) == 2:
        results["compilation"]["compiled"] = max(error(c, e) for c, e in zip(kept["compiled"], kept["eager"]))
    return results


def table(results):
    """docs/parity.md from {model: entry}."""
    checks = [c for c in TOLERANCE if c != "compilation"]
    def cell(entry, check):
        e = entry["errors"][check]
        text = " / ".join(f"{e[m]:.0e}" if e[m] else "exact" for m in ("eager", "compiled") if m in e)
        return text if max(e.values()) <= limit(check, entry.get("dtype", "float32")) else f"**{text}**"
    lines = ["# Parity report", "",
             "How closely NeuroLens reproduces the stock Hugging Face model. Each number is the largest error found,",
             "relative to the largest reference value, as *eager / compiled*. fp32 can represent about 7 digits, so",
             "about 1e-07 is rounding; bf16 only about 2, so 1e-02 is rounding there. *exact* means every bit is the same.",
             "**Bold** is above the tolerance. Models are in fp32 unless marked bf16.", "",
             "| Model | " + " | ".join(c.capitalize() for c in checks) + " | Compiled vs eager |",
             "|" + "---|" * (len(checks) + 2)]
    for name, entry in sorted(results.items()):
        lines.append(f"| {name} | " + " | ".join(cell(entry, c) for c in checks) + f" | {cell(entry, 'compilation')} |")
    lines += ["", "## What is checked", "", "| Check | Compared | Tolerance |", "|---|---|---|"]
    lines += [f"| {c.capitalize()} | {WHAT[c]} | {TOLERANCE[c]:.0e} (bf16: {limit(c, 'bfloat16'):.0e}) |" for c in TOLERANCE]
    lines += ["", "The reference is the stock model with ordinary forward hooks and autograd. Eager patching and ablation cover",
              "every layer; compiled covers one site of each kind, because every site compiles its own program.", "",
              "Qwen2.5 is bold in bf16 because the reference itself is imprecise there: at layer 22, `mlp_out` of the stock",
              "eager bf16 model is 52% off fp32, while the stock compiled model and compiled NeuroLens are both 15% off.", "",
              "## Where it was measured", "", "| Model | Device | torch | transformers | NeuroLens | Date |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | " + " | ".join(e[k] for k in ("device", "torch", "transformers", "neurolens", "date")) + " |"
              for n, e in sorted(results.items())]
    lines += ["", "Reproduce one row with `python scripts/parity_report.py <model>`."]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model", nargs="?")
    p.add_argument("--merge", nargs="+", default=[], help="add the entries of other result files")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--out", type=Path, default=DOCS / "parity.json")
    args = p.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for path in args.merge:
        results.update(json.loads(Path(path).read_text()))

    if args.model:
        cfg = AutoConfig.from_pretrained(args.model)
        kw = {"attn_implementation": "eager"} if getattr(cfg, "attn_logit_softcapping", None) else {}
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype), **kw).to(args.device).eval()
        model.requires_grad_(False)
        errors = measure(model, AutoTokenizer.from_pretrained(args.model))
        device = torch.cuda.get_device_name() if args.device.startswith("cuda") else f"CPU ({platform.machine()})"
        name = args.model + (" (bf16)" if args.dtype == "bfloat16" else "")
        results[name] = {"errors": errors, "dtype": args.dtype, "device": device, "torch": torch.__version__,
                               "transformers": transformers.__version__, "neurolens": neurolens.__version__,
                               "date": time.strftime("%Y-%m-%d")}
        for check, by_mode in errors.items():
            worst = max(by_mode.values())
            shown = ", ".join(f"{m} {e:.1e}" for m, e in by_mode.items())
            print(f"{check:12s} {'ok  ' if worst <= limit(check, args.dtype) else 'HIGH'} {shown}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    args.out.with_suffix(".md").write_text(table(results), encoding="utf-8")
    print("wrote", args.out, "and", args.out.with_suffix(".md"))


if __name__ == "__main__":
    main()