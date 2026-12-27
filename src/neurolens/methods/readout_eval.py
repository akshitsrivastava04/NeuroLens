"""Evaluate lenses on latent-variable readout items, including the J-lens paper's six
evaluation tasks (jpp_lens repo, data/jlens/evaluations; Apache-2.0, loaded at runtime).
"""
import json
from collections import Counter
from pathlib import Path

import torch

from neurolens.utils.tokens import word_ids
from neurolens.methods.jpp_weights import (ReadoutItem, build_pairs, exact_pass, expert_logits, hit_margins, macro_mean, readout_exclusion_mask, transports,)


NUM_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
             "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()

OPS = { 
    "multiplication": ["multiplication", "multiply", "times", "*", "×"],
    "addition": ["addition", "add", "plus", "+"],
    "subtraction": ["subtraction", "subtract", "minus", "-"],
    "division": ["division", "divide", "divided", "/", "÷"],
}

def expand(word):
    if word.isdigit() and int(word) < len(NUM_WORDS):
        return [word, NUM_WORDS[int(word)]]
    return OPS.get(word, [word])

def candidate_ids(tok, word):
    """Single-token ids for common spellings of `word` (' Paris', ' paris', 'Paris')."""
    ids = set()
    for v in {f" {word}", f" {word.lower()}", f" {word.capitalize()}", word}:
        enc = word_ids(tok, v) if v[0] == " " else tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
    return sorted(ids)

def _readout_position(tok, text, slug, prompt, target):
    """(position, answer_id) following the evaluations README"""
    enc = tok(text, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if target is not None:
        first = next(i for i, (s, e) in enumerate(offsets) if e > len(prompt))
        return first - 1, enc["input_ids"][first]
    if slug == "poetry":
        nl = [i for i, (s, e) in enumerate(offsets) if "\n" in text[s:e]]
        return (nl[-1] if nl else len(offsets) - 1), None
    return len(offsets) - 1, None

def load_jlens_evals(root, tok, slugs=None):
    """ReadoutItems from lens-eval-*.json under `root`. Returns (items, skipped counts )"""
    items, skipped = [], Counter()
    for path in sorted(Path(root).glob("lens-eval-*.json")):
        slug = path.stem.removeprefix("lens-eval-")
        if slugs and slug not in slugs:
            continue 

        for raw in json.loads(path.read_text())["items"]:
            if not isinstance(raw["prompt"], str):
                skipped[f"{slug}:multiturn"] += 1
                continue
            target = raw.get("target")
            text = raw["prompt"] + target if target else raw["prompt"]
            pos, answer = _readout_position(tok, text, slug, raw["prompt"], target)
            inter = {}
            for w in raw["intermediates"]:
                ids = sorted({i for v in expand(w) for i in candidate_ids(tok, v)})
                if ids:
                    inter[w] = ids
            if not inter:
                skipped[f"{slug}:no-single-token"] += 1
                continue
            items.append(ReadoutItem(text, inter, slug, pos, answer))
    return items, skipped

@torch.no_grad()
def keep_correct(h, items):
    """Drop items whose target the model gets wrong; items without a target are kept."""
    kept = []
    for it in items:
        if it.answer_id is None:
            kept.append(it)
            continue
        logits, _ = h.run(it.prompt)
        if int(logits[0, it.position].argmax()) == it.answer_id:
            kept.append(it)
    return kept

@torch.no_grad()
def _layer_hits(h, lens, items, k, filter_readout):
    pairs = build_pairs(items, h.device)
    excluded = None
    if filter_readout:
        keep = pairs.candidates.flatten().tolist()
        excluded = readout_exclusion_mask(h.tok, h.model.lm_head.out_features, keep).to(h.device)
    T = transports(h, {l: J.unsqueeze(0) for l, J in lens.items()}, items)
    hits = {l: hit_margins(expert_logits(h, T[l])[:, 0], pairs, k, excluded)[0] >= 0 for l in lens}
    return hits, pairs


def readout_pass(h, lens, items, k=10, filter_readout=True):
    """{layer: exact macro pass@k}: each layer scored on its own."""
    hits, pairs = _layer_hits(h, lens, items, k, filter_readout)
    return {l: float(macro_mean(hit.float(), pairs)) for l, hit in hits.items()}


def readout_pass_any(h, lens, items, k=10, filter_readout=True):
    """Macro pass@k where a pair counts if it hits at ANY layer (min-over-layers rank <= k)."""
    hits, pairs = _layer_hits(h, lens, items, k, filter_readout)
    any_hit = torch.stack(list(hits.values())).any(0)
    return float(macro_mean(any_hit.float(), pairs))

def readout_filter(h, items):
    """(vocab, ) mask of tokens left out of the ranking: no letter or digit, unless an item asks for them."""
    keep = build_pairs(items).candidates.flatten().tolist()
    return readout_exclusion_mask(h.tok, h.adapter.module(h.model, "unembed").out_features, keep).to(h.device)

@torch.no_grad()
def best_ranks(h, lens, items, excluded=None):
    """[[rank, ...], ...]: per item, each intermediate's best rank over all layers (1 = top token)"""
    pairs = build_pairs(items, h.device)
    T = transports(h, {l: J.unsqueeze(0) for l, J in lens.items()}, items)
    best = None 
    for l in lens: 
        logits = expert_logits(h, T[l])[:, 0]
        if excluded is not None: 
            logits = logits.masked_fill(excluded[None, :], float("-inf"))
        per_pair = logits[pairs.item]
        score = per_pair.gather(1, pairs.candidates).amax(1, keepdim=True)
        rank = 1 + (per_pair > score).sum(1)
        best = rank if best is None else torch.minimum(best, rank)
    out = [[] for _ in items]
    for i, r in zip(pairs.item.tolist(), best.tolist()):
        out[i].append(r)
    return out

def bootstrap(values, groups, n=10000, seed=0):
    """{group: (mean, low, high)} with 95% intervals from resampling items within each group.

    "ALL" is the mean over groups. For two lenses on the same items, pass the per-item differences:
    an interval that excludes 0 means the difference is larger than the noise from the choice of items."""
    g = torch.Generator().manual_seed(seed)
    values, out, draws = torch.tensor(values, dtype=torch.double), {}, []
    for name in sorted(set(groups)):
        v = values[[i for i, x in enumerate(groups) if x == name]]
        d = v[torch.randint(len(v), (n, len(v)), generator=g)].mean(1)
        draws.append(d)
        out[name] = (v.mean(), d)
    out["ALL"] = (torch.stack([m for m, _ in out.values()]).mean(), torch.stack(draws).mean(0))
    q = torch.tensor([0.025, 0.975], dtype=torch.double)
    return {k: (m.item(), *d.quantile(q).tolist()) for k, (m, d) in out.items()}