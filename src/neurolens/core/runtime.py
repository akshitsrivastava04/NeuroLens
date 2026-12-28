import torch 
from operator import attrgetter
from neurolens.core.capture import capture 
from neurolens.core.rewrite import rewrite 
from neurolens.adapters.base import get_adapter

class Harness: 
    """User facing entry point: prompts in, logits + named activations out."""

    _HEAD_SITES = ("attn_q", "attn_k", "attn_v", "attn_z")

    def __init__(self, model, tokenizer, compile=False, check=True):
        self.model = model.eval().requires_grad_(False)
        self.tok = tokenizer
        self.n_layers = model.config.num_hidden_layers
        self.hidden = model.config.hidden_size
        self.device = next(model.parameters()).device
        self.compile = compile 
        self.adapter = get_adapter(model)
        self.dtype = self.adapter.module(model, "embed").weight.dtype

        if getattr(model.config, "attn_logit_softcapping", None) and model.config._attn_implementation != "eager":
            raise ValueError(f"{model.config.model_type} uses attention soft-capping, which only eager attention "
                             f"computes; load it with from_pretrained(..., attn_implementation='eager')")
        self._ep = None 
        self._programs = {}
        if check:
            self.check_adapter()

    @property
    def n_neurons(self):
        """Neurons per MLP: the input width of its down-projection."""
        return self.adapter.neuron_weights(self.model, 0)[0].shape[1]
    
    def _encode(self, prompt):
        """(ids, mask), each (1, T). prompt: text, or a tensor of token ids."""
        if torch.is_tensor(prompt):
            ids = prompt.reshape(1, -1).to(self.device)
            return ids, torch.ones_like(ids)
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        return enc["input_ids"], enc["attention_mask"]
    

    def _mask(self, seq, positions):
        m = torch.zeros(1, seq, 1, dtype=torch.bool, device=self.device)
        if positions is None:
            m[:] = True
        else:
            m[0, positions, 0] = True
        return m 

    def _program(self, taps, patch_sites, add_sites, ids, mask, lrp=None, proj_sites=()):
        if self._ep is None: 
            with torch.no_grad():        
                self._ep = capture(self.model, ids, mask, dynamic_seq=True)
        key = (tuple(taps), tuple(patch_sites), tuple(add_sites), tuple(proj_sites), lrp)
        if key not in self._programs:
            gm = rewrite(self._ep, self.n_layers, taps=list(taps), patches=list(patch_sites), adds=list(add_sites), projects=list(proj_sites), lrp=lrp, adapter=self.adapter)
            self._programs[key] = torch.compile(gm, fullgraph=True) if self.compile else gm
        return self._programs[key]

    def head_mask(self, seq, heads, positions=None, n_heads=None):
        """Bool mask (1, n_heads, seq, 1) selecting `heads` at `positions` (all if None),
        for patches/adds on attn_q/k/v/z sites."""
        n_heads = n_heads or self.model.config.num_attention_heads
        m = torch.zeros(1, n_heads, seq, 1, dtype=torch.bool, device=self.device)
        pos = slice(None) if positions is None else list(positions)
        for hd in heads:
            m[0, hd, pos, 0] = True
        return m

    def neuron_mask(self, seq, neurons, positions=None):
        """Bool mask (1, seq, n_neurons) selecting `neurons` at `positions` (all if None),
        for patches/adds on mlp_act sites."""
        m = torch.zeros(1, seq, self.n_neurons, dtype=torch.bool, device=self.device)
        pos = slice(None) if positions is None else list(positions)
        for n in neurons:
            m[0, pos, n] = True
        return m
    
    def structure(self):
        """JSON-serializable description of the model: config, parts and every site,
        in forward order. Static: no forward pass needed."""
        a, cfg, L, m = self.adapter, self.model.config, self.n_layers, self.model

        def mod(path):
            return attrgetter(path)(m)

        def params(module):
            return sum(p.numel() for p in module.parameters())

        def site(layer, name, kind, same_as=None):
            s = {"layer": layer, "name": name, "kind": kind}
            if same_as is not None:
                s["same_as"] = list(same_as)
            return s

        layers = []
        for i in range(L):
            base = f"{a.layers}.{i}"
            parts = {}
            for part in ("attn_norm", "attn", "mlp_norm", "mlp"):
                path = f"{base}.{getattr(a, part)}"
                parts[part] = {"path": path, "params": params(mod(path))}
            prev = (0, "embed") if i == 0 else (i - 1, "resid_post")
            layers.append({
                "index": i, "path": base, "params": params(mod(base)), "parts": parts,
                "sites": [site(i, "resid_pre", "stream", same_as=prev),
                          site(i, "attn_in", "receiver"), site(i, "attn_out", "component"),
                          site(i, "attn_q", "head"), site(i, "attn_k", "head"),
                          site(i, "attn_v", "head"), site(i, "attn_z", "head"),
                          site(i, "resid_mid", "stream"),
                          site(i, "mlp_in", "receiver"), site(i, "mlp_act", "neuron"),
                          site(i, "mlp_out", "component"),
                          site(i, "resid_post", "stream")],
            })

        return {
            "model_type": cfg.model_type,
            "name": getattr(cfg, "_name_or_path", None),
            "n_layers": L, "hidden_size": self.hidden, "vocab_size": cfg.vocab_size,
            "n_heads": getattr(cfg, "num_attention_heads", None),
            "head_dim": getattr(cfg, "head_dim", None) or self.hidden // cfg.num_attention_heads,
            "n_kv_heads": getattr(cfg, "num_key_value_heads", None),
            "intermediate_size": self.n_neurons,
            "params": params(m),
            "embed": {"path": a.embed, "params": params(mod(a.embed)),
                      "sites": [site(0, "embed", "stream")]},
            "layers": layers,
            "head": {"final_norm": a.final_norm, "unembed": a.unembed,
                     "sites": [site(L, "readout_in", "receiver")]},
        }

    def _site_shape(self, site,  seq):
        """Activation shape at a site for batch 1: (1, T, hidden) or (1, heads, T, head_dim)."""
        if site[1] in self._HEAD_SITES:
            cfg = self.model.config
            H = cfg.num_attention_heads
            D = getattr(cfg, "head_dim", None) or self.hidden // H 
            return (1, H, seq, D)
        
        if site[1] == "mlp_act":
            return (1, seq, self.n_neurons)
        
        return (1, seq, self.hidden)

    @torch.no_grad()
    def check_adapter(self, prompt="The capital of India is", rtol=1e-3):
        """
        In every layer, the stream coming in + attn_out + mlp_out must equal the stream going out.

        A wrong adapter (module paths, post-norms, position embeddings) fails here, not inside a method.
        The limit is per token, and allows for the model's own rounding in bf16 and fp16.
        """
        rtol = max(rtol, 2 * torch.finfo(self.dtype).eps)
        sites = [(l, s) for l in range(self.n_layers) for s in ("attn_out", "mlp_out", "resid_post")]
        _, acts = self.run(prompt, taps=[(0, "embed")] + sites)
        ids, _ = self._encode(prompt)
        stream = acts[(0, "embed")].float()
        for v in self.adapter.stream_inputs(self.model, ids).values():
            stream = stream + v.float()
        worst = 0.0
        for l in range(self.n_layers):
            attn, mlp, after = (acts[(l, s)].float() for s in ("attn_out", "mlp_out", "resid_post"))
            err = (stream + attn + mlp - after).abs().amax(-1)
            size = torch.stack([stream, attn, mlp, after]).abs().amax((0, -1))
            if (err > rtol * size).any():
                raise ValueError(f"adapter check failed for {self.model.config.model_type}: in layer {l} the components "
                                 f"miss the residual stream by {(err / size).max().item():.1%}; check the adapter's "
                                 "module paths, post-norms and stream inputs")
            worst, stream = max(worst, err.max().item()), after
        return worst
    
    def forward_with_deltas(self, prompt, taps, add_sites, lrp=None, patches=None):
        """
        Forwarrd with zero-valued, grad-enabled add inputs at `add_sites`
        """
        patches = patches or {}
        ids, mask = self._encode(prompt)
        seq = ids.shape[1]
        patch_sites, args = list(patches), []
        for site in patch_sites:
            value, positions = patches[site]
            m = positions.to(self.device) if torch.is_tensor(positions) else self._mask(seq, positions)
            args += [value.detach().to(self.device, self.dtype), m]
        deltas = {s: torch.zeros(self._site_shape(s, seq), device=self.device, dtype=self.dtype, requires_grad=True) for s in add_sites}
        prog = self._program(taps, patch_sites, add_sites, ids, mask, lrp=lrp)
        logits, *acts = prog(ids, mask, *args, *deltas.values())
        return logits, dict(zip(taps, acts)), deltas 
    
    @torch.no_grad()
    def run(self, prompt, taps=(), patches=None, adds=None, projects=None, lrp=None):
        """patches : {(layer, site): (value, positions)}; positions=None means all tokens
        adds    : {(layer, site): (vector, positions)}
        projects: {(layer, site): direction}; removes the direction in-graph, sequentially
        """
        patches, adds, projects = patches or {}, adds or {}, projects or {}
        ids, mask = self._encode(prompt)
        seq = ids.shape[1]

        patch_sites, add_sites, args = list(patches), list(adds), []
        for site in patch_sites:
            value, positions = patches[site]
            m = positions.to(self.device) if torch.is_tensor(positions) else self._mask(seq, positions)
            args += [value.to(self.device, self.dtype), m]

        for site in add_sites:
            vec, positions = adds[site]
            vec = vec.to(self.device, self.dtype)
            m = positions.to(self.device) if torch.is_tensor(positions) else self._mask(seq, positions)
            args.append(m.to(vec.dtype) * vec)

        proj_sites = list(projects)
        for site in proj_sites:
            d = projects[site].to(self.device)
            args.append((d.float() / d.float().norm()).to(self.dtype))                       

        prog = self._program(taps, patch_sites, add_sites, ids, mask, proj_sites=proj_sites, lrp=lrp)
        logits, *acts = prog(ids, mask, *args)
        return logits, dict(zip(taps, acts))

    def run_with_grad(self, prompt, sites, metric, lrp=None, patches=None):
        """Gradient of a scalar metric w.r.t. activations at `sites`.

        metric: function logits -> scalar tensor.
        Returns (metric value, {site: activation}, {site: d metric / d activation}).
        """
        logits, acts, deltas = self.forward_with_deltas(prompt, sites, sites, lrp=lrp, patches=patches)
        value = metric(logits)
        grads = torch.autograd.grad(value, list(deltas.values()))
        return (
            value.detach(),
            {s: a.detach() for s, a in acts.items()},
            dict(zip(sites, grads)),
            )
    