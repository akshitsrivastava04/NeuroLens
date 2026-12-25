"""Pretrained transcoders (Dunefsky et al., 2024): an MLP rewritten as sparse, readable features.

features = act(x @ W_enc + b_enc), mlp_out ~ features @ W_dec + b_dec (+ x @ W_skip), where x is the
MLP's input. The part a transcoder misses is its error: check `transcoder_quality` before trusting it.
"""

import json 
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from neurolens.methods.heads import _logit_dir
from neurolens.utils.progress import Progress

@dataclass
class Transcoder:
    layer: int
    W_enc: torch.Tensor
    W_dec: torch.Tensor
    b_enc: torch.Tensor
    b_dec: torch.Tensor
    threshold: torch.Tensor | None = None 
    W_skip: torch.Tensor | None = None 
    normed_input: bool = True 

    def encode(self, x):
        pre = x @ self.W_enc + self.b_enc
        return pre.relu() if self.threshold is None else pre * (pre > self.threshold)

    def decode(self, features, x):
        out = features @ self.W_dec + self.b_dec
        return out if self.W_skip is None else out + x @ self.W_skip


def load_transcoder(path, layer, normed_input=True, device="cpu"):
    """Read a .safetensors file in Gemma Scope 2 format (w_enc, ...) or circuit-tracer format (W_enc, ...).

    normed_input: False for sets trained on the raw residual, e.g. mntss/transcoder-Llama-3.2-1B
        (its config says feature_input_hook: hook_resid_mid). A Gemma Scope config.json is checked."""

    t = {k: v.float() for k, v in load_file(str(path), device=str(device)).items()}
    if "w_enc" in t:
        config = Path(path).with_name("config.json")
        if config.exists():
            site = json.loads(config.read_text())["hf_hook_point_in"]
            if site != f"model.layers.{layer}.pre_feedforward_layernorm.output":
                raise ValueError(f"expected a transcoder reading layer {layer}'s MLP input, this one reads {site}")
        return Transcoder(layer, t["w_enc"], t["w_dec"], t["b_enc"], t["b_dec"], t["threshold"],
                          t.get("affine_skip_connection"), normed_input)

    skip = t.get("W_skip")
    return Transcoder(layer, t["W_enc"].T, t["W_dec"], t["b_enc"], t["b_dec"],
                      t.get("activation_function.threshold"), None if skip is None else skip.T, normed_input)

def gemma_scope_transcoder(layer, size="270m-pt", width="16k", l0="small", skip=True, device="cpu"):
    """Download one Gemma Scope 2 transcoder for Gemma 3. size: "270m-pt", "270m-it", "1b-pt", ...

    Every layer has width 16k or 262k and l0 "small" or "big". skip: the variant with a linear skip."""
    from huggingface_hub import hf_hub_download

    folder = f"transcoder_all/layer_{layer}_width_{width}_l0_{l0}" + ("_affine" if skip else "")
    repo = f"google/gemma-scope-2-{size}"
    hf_hub_download(repo, f"{folder}/config.json")
    return load_transcoder(hf_hub_download(repo, f"{folder}/params.safetensors"), layer, device=device)

@torch.no_grad()
def _read(h, tc, prompt, extra=()):
    """(MLP input the transcoder reads, features, other activations), all without the batch dimension."""
    _, acts = h.run(prompt, taps=[(tc.layer, "resid_mid"), (tc.layer, "mlp_out"), *extra])
    x = acts[(tc.layer, "resid_mid")]
    if tc.normed_input:
        x = attrgetter(f"{h.adapter.layers}.{tc.layer}.{h.adapter.mlp_norm}")(h.model)(x)
    x = x[0].float()
    return x, tc.encode(x), acts

def transcoder_features(h, tc, prompt):
    """(T, n_features) feature activations on the prompt."""
    return _read(h, tc, prompt)[1]


@torch.no_grad()
def feature_dla(h, tc, prompt, target, baseline=None, pos=-1):
    """(n_features,) direct logit attribution of each feature at position pos.

    features + b_dec + the skip term + the transcoder's error sum to mlp_out's own attribution."""
    last = (h.n_layers - 1, "resid_post")
    _, f, acts = _read(h, tc, prompt, [last])
    return f[pos] * (tc.W_dec @ _logit_dir(h, acts, target, baseline, pos))


@torch.no_grad()
def ablate_features(h, tc, prompt, features, positions=None):
    """Logits with these features' contribution removed from mlp_out; the transcoder's error stays in."""
    features = list(features)
    f = transcoder_features(h, tc, prompt)[:, features]
    return h.run(prompt, adds={(tc.layer, "mlp_out"): (-(f @ tc.W_dec[features])[None], positions)})[0]


@torch.no_grad()
def feature_examples(h, tc, texts, features, k=10, skip_first=1, progress=None, cancel=None):
    """{feature: [{"text", "pos", "value"}, ...]} the k texts where each feature fires hardest.

    Same format as max_activating, for mark_token. Texts where a feature is silent are left out."""
    features = list(features)
    found = {i: [] for i in features}
    p = Progress("feature_examples", len(texts), progress, cancel)
    p.check()
    for n, text in enumerate(texts):
        f = transcoder_features(h, tc, text)[skip_first:, features]
        if len(f):
            for i, value, pos in zip(features, *(v.tolist() for v in f.max(0))):
                if value > 0:
                    found[i].append({"text": n, "pos": pos + skip_first, "value": value})
        p.step()
    return {i: sorted(e, key=lambda e: e["value"], reverse=True)[:k] for i, e in found.items()}


@torch.no_grad()
def transcoder_quality(h, tc, texts, skip_first=1, progress=None, cancel=None):
    """How well the transcoder stands in for the MLP on `texts`:

      l0: active features per token
      fvu: fraction of mlp_out's variance it misses (0 = perfect, 1 = no better than the mean)
      loss, loss_spliced, loss_zeroed: next-token loss (nats) as is, with the transcoder's output in
        place of the MLP's, and with the MLP's output set to zero
      loss_recovered: 1 = as good as the MLP, 0 = as bad as removing it. Unstable when removing the MLP
        barely changes the loss, so compare the three losses too.
    skip_first: tokens left untouched; the first is usually an outlier and not in the training data.
    """
    site = (tc.layer, "mlp_out")
    ys, errors, active, n_next = [], 0.0, 0, 0
    loss = torch.zeros(3, dtype=torch.double)
    p = Progress("transcoder_quality", len(texts), progress, cancel)
    p.check()
    for text in texts:
        ids, _ = h._encode(text)
        x, f, acts = _read(h, tc, text)
        y, new = acts[site][0].float(), tc.decode(f, x)
        ys.append(y[skip_first:])
        errors += (y - new)[skip_first:].pow(2).sum().item()
        active += (f[skip_first:] > 0).sum().item()
        where = list(range(skip_first, len(y)))
        runs = [None, {site: (new[None].to(acts[site]), where)}, {site: (torch.zeros_like(acts[site]), where)}]
        for i, patches in enumerate(runs):
            logits = h.run(text, patches=patches)[0][0, :-1].float()
            loss[i] += F.cross_entropy(logits, ids[0, 1:], reduction="sum").item()
        n_next += len(y) - 1
        p.step()
    y = torch.cat(ys)
    base, spliced, zeroed = (loss / n_next).tolist()
    return {
        "l0": active / len(y),
        "fvu": errors / (y - y.mean(0)).pow(2).sum().item(),
        "loss": base,
        "loss_spliced": spliced,
        "loss_zeroed": zeroed,
        "loss_recovered": (zeroed - spliced) / (zeroed - base) if zeroed != base else float("nan"),
    }