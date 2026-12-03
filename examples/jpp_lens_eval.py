"""Fit a J++ lens and compare it with the logit lens and R-lens on the J-lens readout evals.

Needs the evaluation data from https://github.com/safety-research/jpp_lens (not redistributed)
and the Dolly-15k corpus (`pip install datasets`):

    python examples/jpp_lens_eval.py --evals /path/to/jpp_lens/data/jlens/evaluations

Defaults match the README results (~25 min on a laptop GPU). For a quick look: --n-fit 16.
"""
import argparse
import random
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neurolens.core.runtime import Harness
from neurolens.methods.jpp import combine, count_weights, fit_experts, fit_routers
from neurolens.methods.jpp_weights import fit_expert_weights
from neurolens.methods.readout_eval import _layer_hits, keep_correct, load_jlens_evals

K, SKIP, MAX_TOK = 10, 16, 128


def dolly_corpus(tok, n):
    from datasets import load_dataset
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    out = []
    for r in ds:
        ids = tok(r["instruction"] + " " + r["context"] + " " + r["response"],
                  add_special_tokens=False)["input_ids"]
        if len(ids) >= MAX_TOK:
            out.append(tok.decode(ids[:MAX_TOK]))
            if len(out) == n:
                return out
    raise ValueError(f"only {len(out)} Dolly texts reach {MAX_TOK} tokens")


def split(items, seed):
    """Stratified: 20% of each task for fitting the expert weights, the rest for testing."""
    random.seed(seed)
    dev, test = [], []
    for g in sorted({it.group for it in items}):
        group = [it for it in items if it.group == g]
        random.shuffle(group)
        cut = max(1, len(group) // 5)
        dev += group[:cut]
        test += group[cut:]
    return dev, test


def score(h, lens, items):
    """jpp_lens metric: per item, the fraction of intermediates in the top-k at any layer;
    mean over items per task, then mean over tasks."""
    hits, pairs = _layer_hits(h, lens, items, K, filter_readout=True)
    any_hit = torch.stack(list(hits.values())).any(0).cpu().tolist()
    per_item = defaultdict(list)
    for hit, i in zip(any_hit, pairs.item.cpu().tolist()):
        per_item[i].append(hit)
    by_task = defaultdict(list)
    for i, hs in per_item.items():
        by_task[items[i].group].append(sum(hs) / len(hs))
    scores = {g: sum(v) / len(v) for g, v in by_task.items()}
    scores["ALL"] = sum(scores.values()) / len(scores)
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--evals", required=True, help="jpp_lens/data/jlens/evaluations")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--n-router", type=int, default=200)
    p.add_argument("--n-fit", type=int, default=64)
    p.add_argument("--batch-rows", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to("cuda")
    h = Harness(model, tok)
    layers = list(range(h.n_layers - 1))

    items = keep_correct(h, load_jlens_evals(args.evals, tok)[0])
    dev, test = split(items, args.seed)
    print(f"{len(items)} items the model gets right: {len(dev)} dev, {len(test)} test")

    corpus = dolly_corpus(tok, args.n_router + args.n_fit)
    routers = fit_routers(h, corpus[:args.n_router], layers, skip_first=SKIP, seed=args.seed)
    experts, counts, _ = fit_experts(h, corpus[args.n_router:], layers, routers,
                                     skip_first=SKIP, batch_rows=args.batch_rows)  
    experts = {l: e.to(h.device) for l, e in experts.items()}

    w = fit_expert_weights(h, experts, dev, k=K)
    lenses = {
        "logit": {l: torch.eye(h.hidden, device=h.device) for l in layers},
        "R-lens": combine(experts, count_weights(counts)),      
        "J++": combine(experts, {l: lw.weights.to(h.device) for l, lw in w.items()}),
    }
    results = {name: score(h, lens, test) for name, lens in lenses.items()}

    tasks = sorted(k for k in results["logit"] if k != "ALL") + ["ALL"]
    print(f"\n{'task':>13} | " + " | ".join(f"{n:>7}" for n in lenses))
    for t in tasks:
        print(f"{t:>13} | " + " | ".join(f"{results[n][t]:>7.2f}" for n in lenses))


if __name__ == "__main__":
    main()