"""Draw the attention of the heads that push most towards an answer, as an HTML page."""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neurolens.utils.tokens import first_token, token_texts
from neurolens.core.runtime import Harness
from neurolens.methods.heads import attention_pattern, head_dla
from neurolens.viz import attention_html


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--prompt", default="When Mary and John went to the store, John gave a drink to")
    p.add_argument("--good", default=" Mary")
    p.add_argument("--bad", default=" John")
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--out", default="attention.html")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    h = Harness(AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval(), tok)
    good, bad = (first_token(tok, w) for w in (args.good, args.bad))
    top = head_dla(h, args.prompt, good, bad).top(args.k)

    pattern = attention_pattern(h, args.prompt, sorted({l for l, _, _ in top}))
    tokens = token_texts(tok, h._encode(args.prompt)[0][0].tolist())
    for l, i, score in top:
        last = pattern[l][i, -1]
        print(f"layer {l:2d} head {i:2d}: {score:+.2f} towards {args.good!r}, "
              f"last token reads {tokens[last.argmax()]!r} most ({last.max():.2f})")
    title = f"Top {args.k} heads for{args.good} over{args.bad}"
    print("wrote", attention_html(pattern, tokens, args.out, heads=[(l, i) for l, i, _ in top], title=title))


if __name__ == "__main__":
    main()