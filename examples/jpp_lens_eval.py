"""Fit a J++ lens and compare it with the logit lens, J-lens and R-lens on the J-lens readout evals.

Needs the evaluation data from https://github.com/safety-research/jpp_lens (not redistributed)
and the Dolly-15k corpus (`pip install datasets`):

    python examples/jpp_lens_eval.py --evals /path/to/jpp_lens/data/jlens/evaluations --out results.json

Every item is scored on held-out data: items are split into 5 folds per task, the J++ weights are fitted
on one fold and tested on the other four, and each item's score is the mean over its four tests.
Results are saved after every seed, and finished seeds are skipped, so an interrupted run can go on.
For a quick look: --n-fit 4 --n-router 20 --seeds 0 --folds 2.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neurolens.core.lrp import RLENS
from neurolens.core.runtime import Harness
from neurolens.methods.jpp import combine, count_weights, fit_experts, fit_routers
from neurolens.methods.jpp_weights import fit_expert_weights
from neurolens.methods.readout_eval import best_ranks, bootstrap, keep_correct, load_jlens_evals, readout_filter

K, SKIP, MAX_TOK = 10, 16, 128
LENSES = ["logit", "J-lens", "R-lens", "J++ no LRP", "J++"]
COMPARE = [("J++", "J-lens"), ("J++", "R-lens"), ("J++", "J++ no LRP")]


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


def folds(items, n, seed):
    """Fold number per item, balanced within each task."""
    rng, fold = random.Random(seed), [0] * len(items)
    for g in sorted({it.group for it in items}):
        idx = [i for i, it in enumerate(items) if it.group == g]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            fold[i] = j % n
    return fold


def score(ranks):
    """One item: share of its intermediates in the top 10 / top 100, and their mean log rank."""
    return [sum(r <= 10 for r in ranks) / len(ranks), sum(r <= 100 for r in ranks) / len(ranks),
            sum(math.log(r) for r in ranks) / len(ranks)]


def mean(rows):
    return [sum(c) / len(c) for c in zip(*rows)]


def run_seed(h, items, corpus, args, seed):
    """{lens: [[pass@10, pass@100, mean log rank], ...] per item}"""
    layers = list(range(h.n_layers - 1))
    excluded = readout_filter(h, items)
    fold = folds(items, args.folds, seed)
    eye = torch.eye(h.hidden, device=h.device)
    out = {"logit": [score(r) for r in best_ranks(h, {l: eye for l in layers}, items, excluded)]}
    routers = fit_routers(h, corpus[:args.n_router], layers, skip_first=SKIP, seed=seed)
    for pooled, jpp, lrp in (("J-lens", "J++ no LRP", None), ("R-lens", "J++", RLENS)):
        t = time.time()
        experts, counts, _ = fit_experts(h, corpus[args.n_router:], layers, routers, skip_first=SKIP,
                                         batch_rows=args.batch_rows, lrp=lrp)
        experts = {l: e.cpu() for l, e in experts.items()}
        print(f"  seed {seed}, {jpp}: experts {(time.time() - t) / 60:.1f} min", flush=True)
        lens = {l: J.to(h.device) for l, J in combine(experts, count_weights(counts)).items()}
        out[pooled] = [score(r) for r in best_ranks(h, lens, items, excluded)]
        tests = [[] for _ in items]
        t = time.time()
        for f in range(args.folds):
            w = fit_expert_weights(h, experts, [it for it, x in zip(items, fold) if x == f], k=K)
            lens = {l: J.to(h.device) for l, J in combine(experts, {l: x.weights for l, x in w.items()}).items()}
            held_out = [i for i, x in enumerate(fold) if x != f]
            for i, r in zip(held_out, best_ranks(h, lens, [items[i] for i in held_out], excluded)):
                tests[i].append(score(r))
        out[jpp] = [mean(t) for t in tests]
        print(f"  seed {seed}, {jpp}: weights {(time.time() - t) / 60:.1f} min", flush=True)
    return out


def summary(results):
    """Print the tables from a results file; scores are averaged over seeds before the bootstrap."""
    groups, seeds = results["groups"], list(results["seeds"].values())
    per_item = {n: [mean(rows) for rows in zip(*(s[n] for s in seeds))] for n in LENSES}
    tasks = sorted(set(groups)) + ["ALL"]
    print(f"\n{results['model']}: {len(groups)} items, {len(seeds)} seed(s)")
    for j, title in enumerate(["pass@10", "pass@100"]):
        table = {n: bootstrap([r[j] for r in per_item[n]], groups, n=2) for n in LENSES}
        print(f"\n{title:>13} | {'items':>5} | " + " | ".join(f"{n:>10}" for n in LENSES))
        for t in tasks:
            count = len(groups) if t == "ALL" else groups.count(t)
            print(f"{t:>13} | {count:>5} | " + " | ".join(f"{table[n][t][0]:>10.2f}" for n in LENSES))
    print(f"\n{'median rank':>13} | {'items':>5} | " + " | ".join(f"{n:>10}" for n in LENSES))
    for t in tasks[:-1]:
        idx = [i for i, g in enumerate(groups) if g == t]
        med = {n: math.exp(sorted(per_item[n][i][2] for i in idx)[len(idx) // 2]) for n in LENSES}
        print(f"{t:>13} | {len(idx):>5} | " + " | ".join(f"{med[n]:>10.0f}" for n in LENSES))
    for j, title in enumerate(["pass@10", "pass@100"]):
        print(f"\nDifference in {title} [95% interval over items]; * = excludes 0")
        for a, b in COMPARE:
            d = bootstrap([x[j] - y[j] for x, y in zip(per_item[a], per_item[b])], groups)
            print(f"  {a} - {b}")
            for t in tasks:
                m, lo, hi = d[t]
                print(f"    {t:>13}  {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {'*' if lo > 0 or hi < 0 else ''}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--evals", help="jpp_lens/data/jlens/evaluations")
    p.add_argument("--out", default="jpp_eval.json")
    p.add_argument("--summary", action="store_true", help="only print the tables from --out")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--n-router", type=int, default=200)
    p.add_argument("--n-fit", type=int, default=64)
    p.add_argument("--batch-rows", type=int, default=8)
    args = p.parse_args()
    path = Path(args.out)
    if args.summary:
        return summary(json.loads(path.read_text()))
    if not args.evals:
        p.error("--evals is required")

    settings = {k: getattr(args, k) for k in ("model", "folds", "n_router", "n_fit")}
    results = json.loads(path.read_text()) if path.exists() else {**settings, "seeds": {}}
    if {k: results[k] for k in settings} != settings:
        p.error(f"{path} was made with other settings; choose another --out")

    tok = AutoTokenizer.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h = Harness(AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval(), tok)
    loaded, skipped = load_jlens_evals(args.evals, tok)
    items = keep_correct(h, loaded)
    results["groups"] = [it.group for it in items]
    print(f"{len(items)} of {len(loaded)} items kept (the model gets them right); skipped {dict(skipped)}")
    corpus = dolly_corpus(tok, args.n_router + args.n_fit)
    for seed in args.seeds:
        if str(seed) not in results["seeds"]:
            results["seeds"][str(seed)] = run_seed(h, items, corpus, args, seed)
            path.write_text(json.dumps(results))
    summary(results)


if __name__ == "__main__":
    main()