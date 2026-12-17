"""Model-family adapters: where the standard parts live, so nothing else hard-codes paths."""

from dataclasses import dataclass 
from operator import attrgetter

@dataclass(frozen=True)
class Adapter: 
    layers: str = "model.layers"
    attn: str = "self_attn"
    attn_o: str = "o_proj"
    mlp: str = "mlp"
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
        """LRP / J++ rules exist for Llama-like layout: pre-norm RMS norm, no post-norms"""
        return self.norm == "rms" and self.attn_post_norm is None 
    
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
    layers="transformer.h", attn="attn", attn_o="c_proj", mlp="mlp",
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

