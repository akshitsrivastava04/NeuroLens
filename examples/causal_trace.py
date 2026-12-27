"""Cause trace (Meng et al., 2022)L where does the model store a fact """

import argparse
import torch 
from transformers import AutoModelForCausalLM, AutoTokenizer

from neurolens.utils.tokens import first_token
from neurolens.core.runtime import Harness
from neurolens.methods.causal_trace import causal_trace

NAMED = [("Colosseum", "Rome"), ("Louvre", "Paris"), ("Kremlin", "Moscow"), ("Parthenon", "Athens"),
         ("Acropolis", "Athens"), ("Taj Mahal", "Agra")]
GENERIC = [("Eiffel Tower", "Paris"), ("Brandenburg Gate", "Berlin"), ("Trevi Fountain", "Rome"),
           ("Buckingham Palace", "London"), ("Sagrada Familia church", "Barcelona"), ("Empire State Building", "New")]


def check(h, samples):
    """Which subject token carries the fact in the first half of the model? ROME says the last one."""
    for group, facts in (("last token completes the name", NAMED), ("last token is a generic word", GENERIC)):
        print(f"\n{group}")
        last = known = 0
        for subject, city in facts:
            prompt = f"The {subject} is in the city of"
            answer = first_token(h.tok, " " + city)
            if h.run(prompt)[0][0, -1].argmax().item() != answer:
                print(f"  {subject:24s} skipped: the model doesn't answer {city!r}")
                continue
            r = causal_trace(h, prompt, subject, answer, sites=("resid_post",), layers=range(0, h.n_layers // 2, 2),
                             n_samples=samples)
            effect = r["effects"]["resid_post"][:, r["subject"]].max(0).values      # best layer per subject token
            ids = h._encode(prompt)[0][0]
            shown = "  ".join(f"{h.tok.decode([ids[p]])!r} {e:+.2f}" for p, e in zip(r["subject"], effect.tolist()))
            print(f"  {subject:24s} p {r['p_clean']:.2f} -> {r['p_corrupt']:.2f}   {shown}")
            known += 1
            last += int(effect.argmax()) == len(effect) - 1
        print(f"  strongest at the last subject token: {last} of {known}")

def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--prompt", default="The Eiffel Tower is in the city of")
    p.add_argument("--subject", default="Eiffel Tower")
    p.add_argument("--answer", default=" Paris")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--check", action="store_true", help="compare subjects whose last token does or doesn't name them")

    args = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev)
    h = Harness(model, tok)

    if args.check:
        return check(h, args.samples)
  
    answer = first_token(tok, args.answer)

    r = causal_trace(h, args.prompt, args.subject, answer, sites=("resid_post",), n_samples=args.samples)
    for s in ("mlp_out", "attn_out"):                      
        rs = causal_trace(h, args.prompt, args.subject, answer, sites=(s,),
                          n_samples=args.samples, window=args.window)
        r["effects"][s] = rs["effects"][s]

    labels = [repr(tok.decode([i])) for i in tok(args.prompt)["input_ids"]]
    print(f"p(answer): clean {r['p_clean']:.3f}, subject corrupted {r['p_corrupt']:.3f}")
    print("subject tokens:", [labels[i] for i in r["subject"]])
    for site, grid in r["effects"].items():
        print(f"\n{site}: top 5 restores (layer, token, recovered probability)")
        top = grid.flatten().topk(5)
        for v, idx in zip(top.values, top.indices):
            layer, pos = divmod(idx.item(), grid.shape[1])
            print(f"  L{layer:>2}  {labels[pos]:>12}  {v.item():+.3f}")


if __name__ == "__main__":
    main()