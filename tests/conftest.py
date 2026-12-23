import pytest 
import torch 
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import gc
import os
from neurolens.adapters import get_adapter

MODELS = os.environ.get(
    "NEUROLENS_MODELS",
    "Qwen/Qwen2.5-0.5B-Instruct,meta-llama/Llama-3.2-1B-Instruct,Qwen/Qwen3-0.6B").split(",")

if os.environ.get("NEUROLENS_BIG_MODELS"):       
    MODELS.append("HuggingFaceTB/SmolLM2-1.7B-Instruct")

ATOL = 1e-4

@pytest.fixture(autouse=True)
def _skip_needs_lrp(request):
    for marker, flag in (("needs_lrp", "lrp_supported"), ("needs_jpp", "jpp_supported")):
        if request.node.get_closest_marker(marker) and "lm" in request.fixturenames:
            if not getattr(get_adapter(request.getfixturevalue("lm")[1]), flag):
                pytest.skip(f"family without {flag}")
            
@pytest.fixture(autouse=True)
def _free_compile_caches():
    yield
    torch._dynamo.reset()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
@pytest.fixture(scope="session", params=MODELS, ids=lambda m: m.split("/")[-1])
def lm(request):
    tok = AutoTokenizer.from_pretrained(request.param)
    assert len(tok("The capital of India is")["input_ids"]) > 2, \
    f"{request.param}: tokenizer looks broken (sentence became <=2 tokens); download its files once with HF_HUB_OFFLINE=0"
    cfg = AutoConfig.from_pretrained(request.param)
    kw = {"attn_implementation": "eager"} if getattr(cfg, "attn_logit_softcapping", None) else {}
    model = AutoModelForCausalLM.from_pretrained(request.param, dtype=torch.float32, **kw).eval()
    yield tok, model
    del model
    torch._dynamo.reset()  
    gc.collect() 

def pytest_collection_modifyitems(items):
    """Tests that load a model (the `lm` fixture) are slow: CI's fast job skips them."""
    for item in items:
        if "lm" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.slow)

def uncap(model, logits):
    """Undo the final-logit soft-cap (Gemma 2), for comparing with linear decompositions (DLA)."""
    cap = getattr(model.config, "final_logit_softcapping", None)
    return cap * torch.atanh(logits / cap) if cap else logits


def softcap(model, logits):
    """Apply the final-logit soft-cap the way the model does (for lens references)."""
    cap = getattr(model.config, "final_logit_softcapping", None)
    return cap * torch.tanh(logits / cap) if cap else logits
