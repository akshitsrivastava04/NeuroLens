"""Forward Hooks vs Graph rewriting: latency, memory, and recompiles on the same work"""

import argparse
import json 
import statistics
import time 

import torch 
from transformers import AutoModelForCausalLM, AutoTokenizer


from neurolens.core.runtime import Harness

PROMPT = ("Interpretability research asks which internal computations produce a model's "
          "behaviour, and whether those explanations hold up under intervention. ") * 4

def graphs():
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]

def measure(fn, n_warm, n_iter):
    """First-call seconds, median ms, peak MB, graphs compiled during the timed loop."""

    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); fn(0); torch.cuda.synchronize(); first = time.perf_counter() - t
    for i in range(n_warm):
        fn(i + 1)
    torch.cuda.synchronize()
    g0, times = graphs(), []
    for i in range(n_iter):
        t = time.perf_counter(); fn(n_warm + 1 + i); torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1e3)
    return {"first_s": round(first, 2), "median_ms": round(statistics.median(times), 2),
            "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "graphs_in_loop": graphs() - g0}

class Hooked: 
    """the usual approach : forward  hooks or decode layer"""

    def __init__(self, model, tok, compile):
        self.model, self.tok, self.handles = model, tok, []
        self.fwd = torch.compile(model) if compile else model 
        self.store, self.box={}, [None]

    def clear(self):
        for hd in self.handles: 
            hd.remove()
        self.handles, self.store = [], {}

    def tap_all(self):
        for i, layer in enumerate(self.model.model.layers):
            def hook(_m, _i, out, i=i):
                self.store[i] = out[0] if isinstance(out, tuple) else out
            self.handles.append(layer.register_forward_hook(hook))

    def steer(self, layer):
        def hook(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] + self.box[0],) + out[1:]
            return out + self.box[0]
        self.handles.append(self.model.model.layers[layer].register_forward_hook(hook))

    def __call__(self):
        enc = self.tok(PROMPT, return_tensors="pt").to(self.model.device)
        return self.fwd(**enc, use_cache=False).logits

    def recompile(self):
        """Compile after hooks change: the careful way to combine hooks and torch.compile."""
        torch._dynamo.reset()
        self.fwd = torch.compile(self.model)

def close(a, b):
    """Same values up to float noise, relative to the reference's scale."""
    return bool(torch.allclose(a, b, atol=1e-3 * b.abs().max().item()))


def reference(model, tok, args, vecs):
    """Ground truth from uncompiled hooks: taps, steered logits for vecs[0] and vecs[-1]."""
    hk = Hooked(model, tok, compile=False)
    hk.tap_all(); hk(); taps = [hk.store[i] for i in range(model.config.num_hidden_layers)]; hk.clear()
    hk.steer(args.layer)
    hk.box[0] = vecs[0]; s0 = hk()
    hk.box[0] = vecs[-1]; s1 = hk()
    hk.clear()
    return {"taps": taps, "steer": s0, "steer_last": s1}

def run_variant(name, model, tok, args, vecs, ref):
    compile_ = name.endswith("compiled")
    L = model.config.num_hidden_layers
    taps = [(l, "resid_post") for l in range(L)]
    site = (args.layer, "resid_post")
    out = {}
    torch._dynamo.reset()

    if name.startswith("hooks"):
        hk = Hooked(model, tok, compile_)
        recomp = name == "hooks-recompiled"
        out["plain"] = measure(lambda i: hk(), args.warm, args.iters)

        hk.tap_all() 
        if recomp: hk.recompile()
        out["tap-all"] = measure(lambda i: hk(), args.warm, args.iters)
        hk.store = {}; hk()
        out["tap-all"]["correct"] = len(hk.store) == L and all(
            close(hk.store[i], ref["taps"][i]) for i in range(L))
        hk.clear()

        hk.steer(args.layer); hk.box[0] = vecs[0]
        if recomp: hk.recompile()
        out["steer"] = measure(lambda i: hk(), args.warm, args.iters)
        out["steer"]["correct"] = close(hk(), ref["steer"])

        def new_vec(i):
            hk.box[0] = vecs[i]
            return hk()
        out["steer-new-vec"] = measure(new_vec, args.warm, args.iters)
        out["steer-new-vec"]["correct"] = close(new_vec(len(vecs) - 1), ref["steer_last"])
        hk.clear()
    else:
        h = Harness(model, tok, compile=compile_)
        out["plain"] = measure(lambda i: h.run(PROMPT), args.warm, args.iters)

        out["tap-all"] = measure(lambda i: h.run(PROMPT, taps=taps), args.warm, args.iters)
        _, acts = h.run(PROMPT, taps=taps)
        out["tap-all"]["correct"] = all(close(acts[t], ref["taps"][t[0]]) for t in taps)

        out["steer"] = measure(lambda i: h.run(PROMPT, adds={site: (vecs[0], None)}),
                               args.warm, args.iters)
        out["steer"]["correct"] = close(h.run(PROMPT, adds={site: (vecs[0], None)})[0],
                                        ref["steer"])

        out["steer-new-vec"] = measure(lambda i: h.run(PROMPT, adds={site: (vecs[i], None)}),
                                       args.warm, args.iters)
        out["steer-new-vec"]["correct"] = close(
            h.run(PROMPT, adds={site: (vecs[-1], None)})[0], ref["steer_last"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--out", default="benchmarks/results.json")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to("cuda").eval()
    model.requires_grad_(False)

    torch.manual_seed(0)                                    # same vectors for every variant
    vecs = torch.randn(args.warm + args.iters + 2, model.config.hidden_size, device="cuda") * 0.1
    with torch.no_grad():
        ref = reference(model, tok, args, vecs)             # ground truth: uncompiled hooks

    variants = ["hooks-eager", "hooks-compiled", "hooks-recompiled", "neurolens-eager", "neurolens-compiled"]   
    res = {"model": args.model, "tokens": len(tok(PROMPT)["input_ids"]),
           "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "results": {}}
    for v in variants:
        print(f"running {v} ...", flush=True)
        with torch.no_grad():
            res["results"][v] = run_variant(v, model, tok, args, vecs, ref)

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n{res['model']}, {res['tokens']} tokens, {res['gpu']}, torch {res['torch']}")
    print(f"{'scenario':<14} {'variant':<19} {'median ms':>9} {'first s':>8} "
          f"{'peak MB':>8} {'graphs':>7} {'ok':>6}")
    for scen in ["plain", "tap-all", "steer", "steer-new-vec"]:
        for v in variants:
            r = res["results"][v][scen]
            print(f"{scen:<14} {v:<19} {r['median_ms']:>9} {r['first_s']:>8} "
                  f"{r['peak_mb']:>8} {r['graphs_in_loop']:>7} {str(r.get('correct', '-')):>6}")


if __name__ == "__main__":
    main()