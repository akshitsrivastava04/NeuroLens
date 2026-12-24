"""Model-family adapters: where the standard parts live, so nothing else hard-codes paths."""

from dataclasses import dataclass 
from operator import attrgetter
import torch 

@dataclass(frozen=True)
class Adapter: 
    layers: str = "model.layers"
    attn: str = "self_attn"
    attn_o: str = "o_proj"
    mlp: str = "mlp"
    mlp_down: str = "down_proj"
    attn_norm: str = "input_layernorm"  
    mlp_norm: str = "post_attention_layernorm"
    embed: str = "model.embed_tokens"
    final_norm: str = "model.norm"
    unembed: str = "lm_head"
    norm: str = "rms"
    norm_offset: float = 0.0
    o_proj_transposed: bool = False
    pos_embed: str | None = None
    attn_post_norm: str | None = None 
    mlp_post_norm: str | None = None 

    @property
    def lrp_supported(self):
        """LRP rules exist for pre-norm blocks (RMSNorm + SiLU gate, or LayerNorm + GELU); no post-norms."""
        return self.attn_post_norm is None

    @property
    def jpp_supported(self):
        """J++ weight search also needs an RMSNorm head: a LayerNorm bias breaks its linear readout."""
        return self.lrp_supported and self.norm == "rms"

    @property
    def attn_writer(self):
        """Module whose output the attention block adds to the residual stream"""
        return self.attn_post_norm or self.attn

    @property
    def mlp_writer(self):
        """Module whose output the MLP block adds to the residual stream"""
        return self.mlp_post_norm or self.mlp 

    def frozen_norm(self, norm, x):
        """Norm with statistics frozen at x: c-> scale * P(c). Returns (scale, center)"""
        x = x.float()
        w = norm.weight.float() + self.norm_offset
        if self.norm == "layernorm":
            return w * torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + norm.eps), True
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
        return w * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps), False 

    def head_weights(self, proj, H, D):
        """output projection as (hidden, H, D), whatever is its storage layout"""
        W = proj.weight.t() if self.o_proj_transposed else proj.weight 
        return W.reshape(W.shape[0], H, D)

    def neuron_weights(self, model, layer):
        """MLP down-projection as ((hidden, neurons) weight, bias or None), whatever its storage layout."""
        proj = attrgetter(f"{self.layers}.{layer}.{self.mlp}.{self.mlp_down}")(model)
        return (proj.weight.t() if self.o_proj_transposed else proj.weight), proj.bias

    def post_norm_scale(self, model, layer, raw, part="attn"):
        """The part's ("attn" or "mlp") post-norm frozen at its raw output; 1.0 if the family has none."""
        name = getattr(self, f"{part}_post_norm")
        if name is None:
            return 1.0
        norm = attrgetter(f"{self.layers}.{layer}.{name}")(model)
        return self.frozen_norm(norm, raw)[0]

    def stream_inputs(self, model, ids):
        """What enters the residual stream besides the token embedding: {name: (1, T, hidden)}."""
        if self.pos_embed is None:
            return {}
        pos = torch.arange(ids.shape[1], device=ids.device)
        return {"pos_embed": self.module(model, "pos_embed")(pos)[None]}
    
    def module(self, model, part): 
        """The HF submodule for a part name, e.g. adapter.module(model, 'embed')."""
        return attrgetter(getattr(self, part))(model)

    def graph_names(self):
        """Names as they appear in the exported graph's module scopes."""
        return {"layers": self.layers.rsplit(".", 1)[-1],
                "embed": self.embed.rsplit(".", 1)[-1],
                "final_norm": self.final_norm.rsplit(".", 1)[-1]}

LLAMA_LIKE = Adapter()

GPT2 = Adapter(
    layers="transformer.h", attn="attn", attn_o="c_proj", mlp="mlp", mlp_down="c_proj",
    attn_norm="ln_1", mlp_norm="ln_2", embed="transformer.wte",
    final_norm="transformer.ln_f", unembed="lm_head",
    norm="layernorm", o_proj_transposed=True, pos_embed="transformer.wpe",
)

GEMMA = Adapter(
    mlp_norm="pre_feedforward_layernorm", norm_offset=1.0,
    attn_post_norm="post_attention_layernorm", mlp_post_norm="post_feedforward_layernorm",
)

_REGISTRY = {"llama": LLAMA_LIKE, "qwen2": LLAMA_LIKE, "qwen3": LLAMA_LIKE,  "mistral": LLAMA_LIKE, "gpt2": GPT2, "gemma3_text": GEMMA, "gemma2": GEMMA}             
def register_adapter(model_type, adapter):
    """Add support for a model family: register_adapter('mistral', LLAMA_LIKE)."""
    _REGISTRY[model_type] = adapter

def supported_families():
    """Sorted model_type names that have an adapter registered."""
    return sorted(_REGISTRY)


def is_supported(model):
    """True if this HF model's family has an adapter (check before building a Harness)."""
    return getattr(model.config, "model_type", None) in _REGISTRY

def get_adapter(model):
    mt = getattr(model.config, "model_type", None)
    if mt not in _REGISTRY:
        raise ValueError(f"no adapter for model_type={mt!r}; supported: {supported_families()}. "
                         f"Add one with neurolens.adapters.register_adapter().")
    return _REGISTRY[mt]

