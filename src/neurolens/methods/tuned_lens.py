"""Tuned lens (Belrose et al., 2023): per-layer affine translators before"""

import torch 
import torch.nn.functional as F 
from safetensors.torch import load_file, save_file 
from torch import nn 
from neurolens.utils.progress import Progress, print_progress

from neurolens.methods.lenses import _norm_and_unembed

class TunedLens(nn.Module):
    """h -> h + A_l h + b_l per layer; zero-initialise"""

    def __init__(self, layers, hidden): 
        super().__init__()
        self.layers = list(layers)
        self.translators = nn.ModuleDict({str(l): nn.Linear(hidden, hidden) for l in self.layers})
        for t in self.translators.values():
            nn.init.zeros_(t.weight)
            nn.init.zeros_(t.bias)

    def forward(self, layer, h):
        return h + self.translators[str(layer)](h)

def _taps(layers):
    return [(l, "resid_post") for l in layers]

def train_tuned_lens(h, prompts, layers=None, epochs=3, lr=1e-3, skip_first=1, seed=0, verbose=False, progress=None, cancel=None):
    """Fit translators to minimise KL(final || lens) over all positions after skip_first."""
    layers = list(range(h.n_layers - 1)) if layers is None else list(layers)
    torch.manual_seed(seed)
    lens = TunedLens(layers, h.hidden).to(h.device)
    norm, unembed = _norm_and_unembed(h.model)
    opt = torch.optim.Adam(lens.parameters(), lr=lr)

    if verbose and progress is None:
        progress = print_progress
    p = Progress("train_tuned_lens", epochs * len(prompts), progress, cancel)
    p.check()
    
    for ep in range(epochs):
        total = 0.0
        for prompt in prompts:
            logits, acts = h.run(prompt, taps=_taps(layers))                 
            target = logits[0, skip_first:].log_softmax(-1)
            opt.zero_grad()
            for l in layers:                                                
                x = acts[(l, "resid_post")][0, skip_first:]                 
                logq = unembed(norm(lens(l, x))).log_softmax(-1)
                loss = F.kl_div(logq, target, log_target=True, reduction="batchmean") / len(layers)
                loss.backward()
                total += loss.item()
                p.step(epoch=ep)
            opt.step()

    return lens

@torch.no_grad()
def tuned_lens(h, lens, prompt, layers=None, position=-1):
    """Same return shape as logit_lens: (final_logits, {layer: (1, vocab) logits})."""
    layers = lens.layers if layers is None else list(layers)
    final, acts = h.run(prompt, taps=_taps(layers))
    norm, unembed = _norm_and_unembed(h.model)
    return final, {l: unembed(norm(lens(l, acts[(l, "resid_post")][:, position]))) for l in layers}

@torch.no_grad()
def lens_kl(h, prompts, lens=None, layers=None, skip_first=1):
    """Mean per-token KL(final || lens) per layer. lens=None scores the logit lens"""
    layers = (lens.layers if lens is not None else list(range(h.n_layers - 1))) if layers is None else list(layers)
    norm, unembed = _norm_and_unembed(h.model)
    sums, n = {l: 0.0 for l in layers}, 0 
    for prompt in prompts: 
        logits, acts = h.run(prompt, taps=_taps(layers))
        target = logits[0, skip_first:].log_softmax(-1)
        for l in layers:
            x = acts[(l, "resid_post")][0, skip_first:]
            if lens is not None: 
                x = lens(l, x)
            logq = unembed(norm(x)).log_softmax(-1)
            sums[l] += F.kl_div(logq, target, log_target=True, reduction="sum").item()
        n += target.shape[0]
    return {l: s / n for l, s in sums.items()}

def save_tuned_lens(lens, path): 
    t = {}
    for l in lens.layers:
        tr = lens.translators[str(l)]
        t[f"L{l}.weight"] = tr.weight.detach().cpu().contiguous()
        t[f"L{l}.bias"] = tr.bias.detach().cpu().contiguous()
    save_file(t, str(path))

def load_tuned_lens(path, device="cpu"):
    t = load_file(str(path))
    layers = sorted({int(k[1:].split(".")[0]) for k in t})
    lens = TunedLens(layers, t[f"L{layers[0]}.weight"].shape[0])
    with torch.no_grad():
        for l in layers:
            lens.translators[str(l)].weight.copy_(t[f"L{l}.weight"])
            lens.translators[str(l)].bias.copy_(t[f"L{l}.bias"])
    return lens.to(device)