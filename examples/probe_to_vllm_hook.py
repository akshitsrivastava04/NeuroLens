"""Find a steering direction with NeuroLens, export it for vLLM-Hook, serve it.

Run from a vLLM-Hook checkout (its config paths resolve against the working directory):

    VLLM_WORKER_MULTIPROC_METHOD=spawn python path/to/probe_to_vllm_hook.py --out ./export

Add --compare to also run NeuroLens's own steered decoding and check they match
(use with --fp32: vLLM must run float32 and eager for token-exact agreement).
"""

import argparse
import json 
from pathlib import Path 

POS = ["I love this, it is wonderful.", "What a great and happy day.", "This is excellent news."]
NEG = ["I hate this, it is awful.", "What a terrible and sad day.", "This is dreadful news."]

def find_and_export(args):
    import torch 
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from interp_harness.core.runtime import Harness
    from interp_harness.export.vllm_hook import export_steering, prompt_hash

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    h = Harness(model, tok)
    site = (args.layer, "resid_post")

    def mean_last(prompts):
        return torch.stack([h.run(p, taps=[site])[1][site][0, -1] for p in prompts]).mean(0)

    d = mean_last(POS) - mean_last(NEG)
    
    if d.norm() < 1e-6:
        raise ValueError("steering direction is ~0: check the POS/NEG prompt sets")
    
    cfg = export_steering(Path(args.out).resolve(), args.name, args.model, d, [site],  coefficient=args.coef, provenance={"method": "diff_of_means", "prompts_hash": prompt_hash(POS + NEG)})
    print("exported", cfg)

    ours = None 
    if args.compare:
        ids = tok(args.prompt, return_tensors="pt")["input_ids"][0].tolist()
        text = args.prompt
        for _ in range(args.max_tokens):
            logits, _ = h.run(text, adds={site: (args.coef * d, None)})
            ids.append(int(logits[0, -1].argmax()))
            text = tok.decode(ids, skip_special_tokens=True)
        ours = text[len(args.prompt):]
    return cfg, ours

def serve(args, cfg):
    from vllm import SamplingParams
    from mia import MiaLLM

    kw = {"dtype": "float32", "enforce_eager": True} if args.fp32 else {}
    llm = MiaLLM(model=args.model, worker_name="steer", config_file=str(cfg), **kw)
    steer = json.loads(Path(cfg).read_text())["steering"]
    sp = lambda **e: SamplingParams(temperature=0.0, max_tokens=args.max_tokens, **e)
    steered = llm.generate(args.prompt, sp(extra_args={"steer": steer}))[0].outputs[0].text
    plain = llm.generate(args.prompt, sp(), use_hook=False)[0].outputs[0].text
    return steered, plain

def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--coef", type=float, default=4.0)
    p.add_argument("--out", default="export")
    p.add_argument("--name", default="sentiment")
    p.add_argument("--prompt", default="I went to the new restaurant last night and")
    p.add_argument("--max-tokens", type=int, default=12)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()

    cfg, ours = find_and_export(args)
    steered, plain = serve(args, cfg)
    print("\nvLLM-Hook steered :", repr(steered))
    print("vLLM-Hook plain   :", repr(plain))
    if ours is not None:
        print("NeuroLens steered :", repr(ours))
        print("match:", ours == steered)


if __name__ == "__main__":                                    
    main()