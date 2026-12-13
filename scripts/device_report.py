"""Device report for NeuroLens: environment, parity vs HF, gradients, timing.
Usage: python scripts/device_report.py [model]   (paste the JSON into an issue)"""

import json 
import platform
import sys
import time 

import torch 
from transformers import AutoModelForCausalLM, AutoTokenizer 

import neurolens
from neurolens import Harness

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "The Eiffel Tower is in the city of"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()

def env():
    d = {"neurolens": neurolens.__version__, "torch": torch.__version__,
         "python": platform.python_version(), "machine": platform.machine(),
         "cuda": torch.version.cuda, "device": DEV, "model": MODEL}
    if DEV == "cuda":
        d["gpu"] = torch.cuda.get_device_name(0)
        d["capability"] = list(torch.cuda.get_device_capability(0))
    try:
        with open("/etc/nv_tegra_release") as f:
            d["l4t"] = f.readline().strip()
    except OSError:
        pass
    return d

def check(model, tok, compile_):
    r = {"compile": compile_}
    try: 
        h = Harness(model, tok, compile=compile_)
        ids, mask = h._encode(PROMPT)
        with torch.no_grad():
            ref = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            if DEV == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter(); lg, _ = h.run(PROMPT); sync()
            r["first_call_s"] = round(time.perf_counter() - t0, 2)
            t0 = time.perf_counter()
            for _ in range(5):
                h.run(PROMPT)
            sync()
            r["steady_ms"] = round((time.perf_counter() - t0) / 5 * 1e3, 1)
            r["max_abs_diff_vs_hf"] = (lg - ref).abs().max().item()
            l = h.n_layers // 2
            _, acts = h.run(PROMPT, taps=[(l, "attn_z")])
            r["head_site_shape"] = list(acts[(l, "attn_z")].shape)
        _, _, g = h.run_with_grad(PROMPT, [(l, "resid_post")], lambda x: x[0, -1].sum())
        r["grad_ok"] = bool(g[(l, "resid_post")].abs().sum() > 0)
        if DEV == "cuda":
            r["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        r["ok"] = r["max_abs_diff_vs_hf"] < 1e-3 and r["grad_ok"]
    except Exception as e:
        r["ok"], r["error"] = False, f"{type(e).__name__}: {e}"[:500]
    return r


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
    report = {"env": env(), "eager": check(model, tok, False), "compiled": check(model, tok, True)}
    print(json.dumps(report, indent=2))