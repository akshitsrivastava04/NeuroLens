"""Stream activations to disk as safetensors shards, and read them back in as needed. This is useful for large models that don't fit in memory."""

import json 
from pathlib import Path 

import torch 
from safetensors.torch import save_file, load_file

def _site_key(site):
    layer, name = site
    return f"L{layer}.{name}"

class ActivationWriter:
    """Writes one series of shard per site. Use as a context manager"""

    def __init__(self, root, sites, shard_rows=4096, dtype=torch.float32, meta=None): 
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.sites, self.shard_rows, self.dtype = list(sites), shard_rows, dtype
        self.meta = meta or {}
        self.n_prompts = 0
        self._buf = {s: [] for s in self.sites}    
        self._rows = {s: 0 for s in self.sites}   
        self._shards = {s: 0 for s in self.sites}

    def add(self, acts, positions):
        """Add one prompt's rows: acts = {site: (n, hidden)}, positions = {site: (n,) token indices}"""

        idx = torch.full((len(positions), ), self.n_prompts, dtype=torch.int64)
        for s in self.sites: 
            a = acts[s].detach().to("cpu", self.dtype)
            self._buf[s].append((a, idx, positions.cpu()))
            self._rows[s] += a.shape[0]
            if self._rows[s] > self.shard_rows:
                self._flush(s)
        self.n_prompts += 1

    def _flush(self, s): 
        if not self._buf[s]: 
            return 
        a, i, p = (torch.cat(parts) for parts in zip(*self._buf[s]))
        name = f"{_site_key(s)}.{self._shards[s]:05d}.safetensors"
        save_file({"acts": a.contiguous(), "prompt_idx": i, "pos": p}, self.root / name)
        self._buf[s], self._rows[s] = [], 0
        self._shards[s] += 1

    def close(self):
        for s in self.sites: 
            self._flush(s)
        manifest = {
            "sites": [list(s) for s in self.sites],
            "shards": {_site_key(s): self._shards[s] for s in self.sites},
            "dtype": str(self.dtype),
            "n_prompts": self.n_prompts,
            **self.meta,
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

def read_manifest(root):
    return json.loads((Path(root) / "manifest.json").read_text())

def iter_shards(root, site): 
    """Yield one shard dict at a time: bounded memory for huge stores"""
    root = Path(root)
    for k in range(read_manifest(root)["shards"][_site_key(site)]):
        yield load_file(root / f"{_site_key(site)}.{k:05d}.safetensors")


def load_site(root, site):
    """Load every shard of one site into memory (fine for small stores)."""
    parts = list(iter_shards(root, site))
    return {key: torch.cat([p[key] for p in parts]) for key in ("acts", "prompt_idx", "pos")}