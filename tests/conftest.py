import pytest 
import torch 
from transformers import AutoModelForCausalLM, AutoTokenizer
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
def _skip_rms_only(request):
    if request.node.get_closest_marker("rms_only") and "lm" in request.fixturenames:
        if get_adapter(request.getfixturevalue("lm")[1]).norm != "rms":
            pytest.skip("RMSNorm families only (LRP / J++ linear readout)")
            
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
    model = AutoModelForCausalLM.from_pretrained(request.param, dtype=torch.float32).eval()
    yield tok, model
    del model
    torch._dynamo.reset()  
    gc.collect() 

def pytest_collection_modifyitems(items):
    """Tests that load a model (the `lm` fixture) are slow: CI's fast job skips them."""
    for item in items:
        if "lm" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.slow)