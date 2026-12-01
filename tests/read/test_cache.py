import torch
from interp_harness.core.runtime import Harness
from interp_harness.read.cache import collect
from interp_harness.read.store import ActivationWriter, load_site, read_manifest

PROMPTS = ["The capital of India is", "Hello there", "One two three four five six"]


def _setup(lm):
    tok, model = lm
    h = Harness(model, tok)
    return tok, h, [(0, "resid_post"), (h.n_layers // 2, "resid_post")]


def test_collect_last_matches_direct_runs(lm):
    _, h, sites = _setup(lm)
    out = collect(h, PROMPTS, sites, positions="last")
    for s in sites:
        assert out["acts"][s].shape == (len(PROMPTS), h.hidden)
    for i, p in enumerate(PROMPTS):
        _, acts = h.run(p, taps=sites)
        for s in sites:
            assert torch.equal(out["acts"][s][i], acts[s][0, -1].cpu())


def test_collect_all_tracks_prompt_and_position(lm):
    tok, h, sites = _setup(lm)
    out = collect(h, PROMPTS, sites, positions="all")
    lengths = [tok(p, return_tensors="pt")["input_ids"].shape[1] for p in PROMPTS]
    assert out["acts"][sites[0]].shape[0] == sum(lengths)
    for i, n in enumerate(lengths):
        assert torch.equal(out["pos"][out["prompt_idx"] == i], torch.arange(n))


def test_disk_roundtrip_with_many_shards(lm, tmp_path):
    _, h, sites = _setup(lm)
    memory = collect(h, PROMPTS, sites, positions="all")
    with ActivationWriter(tmp_path, sites, shard_rows=3, meta={"model": "test"}) as w:
        collect(h, PROMPTS, sites, positions="all", writer=w)

    manifest = read_manifest(tmp_path)
    assert manifest["n_prompts"] == len(PROMPTS) and manifest["model"] == "test"
    for s in sites:
        assert manifest["shards"][f"L{s[0]}.{s[1]}"] > 1   
        disk = load_site(tmp_path, s)
        assert torch.equal(disk["acts"], memory["acts"][s])
        assert torch.equal(disk["prompt_idx"], memory["prompt_idx"])
        assert torch.equal(disk["pos"], memory["pos"])


def test_fp16_store(lm, tmp_path):
    _, h, sites = _setup(lm)
    with ActivationWriter(tmp_path, sites, dtype=torch.float16) as w:
        collect(h, PROMPTS[:1], sites, writer=w)
    assert load_site(tmp_path, sites[0])["acts"].dtype == torch.float16