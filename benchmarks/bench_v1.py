"""Benchmark v1: stock HF, forward hooks and NeuroLens doing the same work, eager and compiled.

    python benchmarks/bench_v1.py Qwen/Qwen2.5-0.5B-Instruct        # one model; needs a CUDA GPU
    python benchmarks/bench_v1.py --merge other.json                # add results from other files

Every result is checked against eager forward hooks. Results go to benchmarks/v1.json, and the tables in
benchmarks/v1.md are rewritten from it. Compile caches are off, so compile times are cold.
"""

import argparse 
import gc 
import json 
import os 
import statistics
import time 
from operator import attrgetter
from pathlib import Path 

if __name__ == "__main__":
    os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"       # must be set before torch is imported

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from neurolens.core.runtime import Harness

CONFIGS = ["stock", "hooks-eager", "hooks-compiled", "neurolens-eager", "neurolens-compiled"]
WORK = {"plain": "forward pass only", "tap-1": "read `resid_post` at 1 layer", "tap-half": "at half the layers",
        "tap-all": "at every layer", "patch": "replace `resid_post` at one layer, last token", "steer": "add a vector at one layer",
        "ablate": "set one `mlp_out` to zero", "project": "remove a direction at one layer",
        "edge-add": "add a vector to what one MLP reads", "gradient": "forward and backward: gradient at every `resid_post`"}
LENGTHS, MAIN = [32, 128, 512], 128
AT_EVERY_LENGTH = ("plain", "tap-all", "steer", "gradient")
LIMIT = {"gradient": 5e-3}                                       # 1e-3 for everything else
TEXT = ("Interpretability research asks which internal computations produce a model's behaviour, and whether "
        "those explanations hold up under intervention. ") * 40


def metric(logits): 
    return logits[0, -1].float().logsumexp(-1)

def tapped(kind, L):
    return {"tap-1": [L // 2], "tap-half": list(range(0, L, 2)), "tap-all": list(range(L)),
            "gradient": list(range(L))}.get(kind, [])

class Hooks:
    """The usual way: forward hooks on the HF model, compiled after they are registered."""

    def __init__(self, model, adapter, kind, compile):
        layers, self.kind, self.box, self.seen, self.handles = adapter.module(model, "layers"), kind, {}, {}, []
        self.model, L = model, len(layers)
        block = layers[L // 2]

        def on(module, edit):
            def hook(_m, _args, out):
                if isinstance(out, tuple):
                    return (edit(out[0]), *out[1:])
                return edit(out)
            self.handles.append(module.register_forward_hook(hook))

        for l in tapped(kind, L):
            def tap(x, l=l):
                x = x + self.box[l] if kind == "gradient" else x
                self.seen[l] = x
                return x
            on(layers[l], tap)
        if kind == "patch":
            on(block, lambda x: torch.cat([x[:, :-1], self.box["v"][:, -1:]], 1))
        elif kind == "steer":
            on(block, lambda x: x + self.box["v"])
        elif kind == "project":
            on(block, lambda x: x - (x @ self.box["v"]).unsqueeze(-1) * self.box["v"])
        elif kind == "ablate":
            on(attrgetter(adapter.mlp_writer)(block), torch.zeros_like)
        elif kind == "edge-add":
            self.handles.append(attrgetter(adapter.mlp_norm)(block).register_forward_pre_hook(
                lambda _m, args: (args[0] + self.box["v"], *args[1:])))
        self.fwd = torch.compile(model) if compile else model

    def __call__(self, ids, v):
        if self.kind == "gradient":
            deltas = {l: torch.zeros(1, ids.shape[1], self.model.config.hidden_size, device=ids.device,
                                     requires_grad=True) for l in range(self.model.config.num_hidden_layers)}
            self.box.update(deltas)
            logits = self.fwd(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            return [logits.detach(), *torch.autograd.grad(metric(logits), list(deltas.values()))]
        self.box["v"] = v
        with torch.no_grad():
            logits = self.fwd(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        return [logits, *(self.seen[l] for l in sorted(self.seen))]

    def close(self):
        for h in self.handles:
            h.remove()


class NeuroLens:
    """The same work as inputs and outputs of a rewritten graph."""

    def __init__(self, model, tok, kind, compile):
        self.h, self.kind = Harness(model, tok, compile=compile, check=False), kind
        self.taps = [(l, "resid_post") for l in tapped(kind, self.h.n_layers)]

    def __call__(self, ids, v):
        if self.kind == "gradient":
            kept = []
            def keep(logits):
                kept.append(logits.detach())
                return metric(logits)
            _, _, grads = self.h.run_with_grad(ids, self.taps, keep)
            return [*kept, *grads.values()]
        mid = self.h.n_layers // 2
        stream, mlp_out, mlp_in = (mid, "resid_post"), (mid, "mlp_out"), (mid, "mlp_in")
        edits = {"patch": {"patches": {stream: (v, [-1])}}, "steer": {"adds": {stream: (v, None)}},
                 "project": {"projects": {stream: v}}, "ablate": {"patches": {mlp_out: (v, None)}},
                 "edge-add": {"adds": {mlp_in: (v, None)}}}.get(self.kind, {})
        logits, acts = self.h.run(ids, taps=self.taps, **edits)
        return [logits, *acts.values()]

    def close(self):
        pass


class Stock:
    """The untouched HF model: the floor. Its gradient is the one at the input embeddings."""

    def __init__(self, model, adapter, kind):
        self.model, self.embed, self.kind = model, adapter.module(model, "embed"), kind

    def __call__(self, ids, v):
        if self.kind == "gradient":
            x = self.embed(ids).detach().requires_grad_()
            logits = self.model(inputs_embeds=x, attention_mask=torch.ones_like(ids), use_cache=False).logits
            return [*torch.autograd.grad(metric(logits), [x])]
        with torch.no_grad():
            return [self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits]

    def close(self):
        pass


def data(kind, base, i):
    """The intervention's value for call i: new numbers every call, same shape."""
    g = torch.Generator().manual_seed(i)
    vec = torch.randn(base.shape[-1], generator=g).to(base)
    return {"patch": base * (1 + 0.01 * i), "steer": 0.1 * vec, "edge-add": 0.1 * vec, "project": vec / vec.norm(),
            "ablate": torch.zeros_like(base)}.get(kind)


def graphs():
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def off(got, want):
    """Largest difference, relative to the largest reference value of the same tensor."""
    return torch.stack([(a - b).abs().max() / b.abs().max() for a, b in zip(got, want, strict=True)]).max().item()


def timed(fn, sync):
    sync()
    start = time.perf_counter()
    fn()
    sync()
    return (time.perf_counter() - start) * 1e3


def bench(model, tok, adapter, ids_by_length, kind, config, args):
    """One configuration doing one kind of work: latency per length, first call, memory, recompiles, correctness."""
    cuda = model.device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    lengths = [n for n in ids_by_length if n == MAIN or kind in AT_EVERY_LENGTH]
    lengths.sort(key=lambda n: n != MAIN)                        # the main length first: its first call is the cold one
    bases, wanted = {}, {}
    check = Hooks(model, adapter, kind, compile=False)
    try:
        for n in lengths:
            ids = ids_by_length[n]
            with torch.no_grad():
                bases[n] = adapter.module(model, "embed")(ids).float()
            wanted[n] = check(ids, data(kind, bases[n], args.warm + args.iters))
    finally:
        check.close()                                            # or a failed run leaves its hooks on the model
    torch._dynamo.reset()
    gc.collect()

    compile = config.endswith("compiled")
    job = {"stock": lambda: Stock(model, adapter, kind), "hooks": lambda: Hooks(model, adapter, kind, compile),
           "neurolens": lambda: NeuroLens(model, tok, kind, compile)}[config.split("-")[0]]()
    out, built = {"ms": {}, "ok": True, "graphs_new_length": 0, "graphs_new_data": 0}, None
    try:
        for n in lengths:
            ids = ids_by_length[n]
            values = [data(kind, bases[n], i) for i in range(args.warm + args.iters + 1)]
            first = timed(lambda: job(ids, values[0]), sync)
            for v in values[1:args.warm]:
                job(ids, v)
            before = graphs()
            if built is not None:
                out["graphs_new_length"] += before - built
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                held = torch.cuda.memory_allocated()
            times = [timed(lambda v=v: job(ids, v), sync) for v in values[args.warm:-1]]
            out["ms"][str(n)] = round(statistics.median(times), 3)
            if n == MAIN:
                q = statistics.quantiles(times, n=4)
                out.update(first_s=round(first / 1e3, 2), spread_ms=round(q[2] - q[0], 3),
                           extra_mb=round((torch.cuda.max_memory_allocated() - held) / 2**20) if cuda else None)
            got, built = job(ids, values[-1]), graphs()
            out["graphs_new_data"] += built - before
            if config != "stock":
                gap = off(got, wanted[n])
                out["off"] = max(gap, out.get("off", 0.0))
                out["ok"] = out["ok"] and gap <= LIMIT.get(kind, 1e-3)
    finally:
        job.close()
    return out


def tables(results):
    """benchmarks/v1.md from {model: entry}."""
    names = ["stock HF", "hooks, eager", "hooks, compiled", "NeuroLens, eager", "NeuroLens, compiled"]
    head = "| " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 1)

    def row(label, entry, kind, show):
        cells = []
        for c in CONFIGS:
            r = entry["results"].get(c, {}).get(kind)
            text = "–" if r is None else r["error"] if "error" in r else show(r)
            cells.append(text if r is None or r.get("ok", True) else f"✗ {text}")
        return f"| {label} | " + " | ".join(cells) + " |"

    out = ["# Benchmark v1", "",
           "The same work done five ways: the stock HF model, forward hooks and NeuroLens, eager and with `torch.compile`.",
           "Hooks are registered *before* compiling, the careful way. Every result is checked against eager forward hooks;",
           "✗ marks a wrong one. Batch 1, fp32, no KV cache. Lower is better everywhere.", "",
           "| Work | What it does |", "|---|---|", *(f"| {k} | {v} |" for k, v in WORK.items()), "",
           "Stock HF can't read or change anything inside; its *gradient* is the one at the input embeddings.", "",
           "Compiled hooks and NeuroLens always pass an explicit attention mask; eager HF drops it when no token is padding.",
           "On Qwen2.5 that alone moves stock HF's own fp32 gradients by about 1e-03, so gradients get a wider limit."]
    for name, e in results.items():
        L = e["layers"]
        out += ["", f"## {name}", "", f"{e['params_m']}M parameters, {L} layers. {e['device']}, torch {e['torch']}, "
                f"transformers {e['transformers']}, {e['date']}. Median of {e['iters']} calls after {e['warm']} warm-up calls."]
        out += ["", f"**Latency, {MAIN} tokens (ms)**", "", "| Work " + head]
        out += [row(k, e, k, lambda r: f"{r['ms'][str(MAIN)]:.1f}") for k in WORK]
        out += ["", "**Latency by prompt length (ms)**, " + " / ".join(map(str, LENGTHS)) + " tokens", "", "| Work " + head]
        out += [row(k, e, k, lambda r: " / ".join(f"{r['ms'][str(n)]:.1f}" for n in LENGTHS)) for k in AT_EVERY_LENGTH]
        out += ["", f"**Memory during a call, on top of the weights, {MAIN} tokens (MB)**", "", "| Work " + head]
        out += [row(k, e, k, lambda r: "–" if r["extra_mb"] is None else str(r["extra_mb"])) for k in WORK]
        out += ["", "**First call, cold (s)**: for NeuroLens this includes exporting and rewriting the graph", "", "| Work " + head]
        out += [row(k, e, k, lambda r: f"{r['first_s']:.1f}") for k in WORK]
        out += ["", "**Recompiles**: with new values every call / with two new prompt lengths", "", "| Work " + head]
        out += [row(k, e, k, lambda r: f"{r['graphs_new_data']} / {r['graphs_new_length']}") for k in AT_EVERY_LENGTH]
        out += ["", "**Largest difference from eager hooks**, over all prompt lengths; above 1e-3 (5e-3 for gradients) counts as wrong", "", "| Work " + head]
        out += [row(k, e, k, lambda r: f"{r['off']:.0e}" if "off" in r else "–") for k in WORK]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model", nargs="?")
    p.add_argument("--merge", nargs="+", default=[])
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("v1.json"))
    args = p.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for path in args.merge:
        results.update(json.loads(Path(path).read_text()))

    if args.model:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device).eval()
        model.requires_grad_(False)
        adapter = Harness(model, tok).adapter                    # also checks that NeuroLens supports the model
        ids = tok(TEXT, return_tensors="pt")["input_ids"].to(args.device)
        ids_by_length = {n: ids[:, :n] for n in LENGTHS}
        assert ids.shape[1] >= max(LENGTHS)
        torch.compile(torch.sin)(torch.ones(8, device=args.device))   # one-time setup of the compiler, not to be timed
        entry = {"device": torch.cuda.get_device_name() if args.device.startswith("cuda") else "CPU",
                 "torch": torch.__version__, "transformers": transformers.__version__, "date": time.strftime("%Y-%m-%d"),
                 "layers": model.config.num_hidden_layers, "params_m": round(sum(x.numel() for x in model.parameters()) / 1e6),
                 "iters": args.iters, "warm": args.warm, "results": {c: {} for c in CONFIGS}}
        for kind in WORK:
            for config in CONFIGS:
                if config == "stock" and kind not in ("plain", "gradient"):
                    continue
                try:
                    r = bench(model, tok, adapter, ids_by_length, kind, config, args)
                except torch.OutOfMemoryError:
                    r = {"error": "out of memory"}
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                entry["results"][config][kind] = r
                print(f"{kind:9s} {config:19s} {r}", flush=True)
            results[args.model] = entry
            args.out.write_text(json.dumps(results, indent=1) + "\n")       # keep what is done if the run is cut short

    args.out.write_text(json.dumps(results, indent=1) + "\n")
    args.out.with_suffix(".md").write_text(tables(results), encoding="utf-8")
    print("wrote", args.out, "and", args.out.with_suffix(".md"))


if __name__ == "__main__":
    main()