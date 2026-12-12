"""Model-family adapters: where the standard parts live, so nothing else hard-codes paths."""

from dataclasses import dataclass 
from operator import attrgetter

@dataclass(frozen=True)
class Adapter: 
    layers: str = "model.layers"
    attn: str = "self_attn"
    attn_o = "o_proj"
    mlp: str = "mlp"
    attn_norm: str = "input_layernorm"  
    mlp_norm: str = "post_attention_layernorm"
    embed: str = "model.embed_tokens"
    final_norm: str = "model.norm"
    unembed: str = "lm_head"

    def module(self, model, part): 
        """The HF submodule for a part name, e.g. adapter.module(model, 'embed')."""
        return attrgetter(getattr(self, part))(model)

    def graph_names(self):
        """Names as they appear in the exported graph's module scopes."""
        return {"layers": self.layers.rsplit(".", 1)[-1],
                "embed": self.embed.rsplit(".", 1)[-1],
                "final_norm": self.final_norm.rsplit(".", 1)[-1]}

LLAMA_LIKE = Adapter()

_REGISTRY = {"llama": LLAMA_LIKE, "qwen2": LLAMA_LIKE, "qwen3": LLAMA_LIKE,  "mistral": LLAMA_LIKE}             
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

