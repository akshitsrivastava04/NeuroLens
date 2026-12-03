import pytest 
import torch 
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import os

MODELS = os.environ.get(
    "NEUROLENS_MODELS", "Qwen/Qwen2.5-0.5B-Instruct,meta-llama/Llama-3.2-1B-Instruct").split(",")

if os.environ.get("NEUROLENS_BIG_MODELS"):        # opt in on machines with more RAM
    MODELS.append("HuggingFaceTB/SmolLM2-1.7B-Instruct")

ATOL = 1e-4

@pytest.fixture(scope="session", params=MODELS, ids=lambda m: m.split("/")[-1])
def lm(request):
    tok = AutoTokenizer.from_pretrained(request.param)
    model = AutoModelForCausalLM.from_pretrained(request.param, dtype=torch.float32).eval()
    yield tok, model
    del model
    torch._dynamo.reset()   # drop compiled graphs (and their weight references)
    gc.collect() 

def pytest_collection_modifyitems(items):
    """Tests that load a model (the `lm` fixture) are slow: CI's fast job skips them."""
    for item in items:
        if "lm" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.slow)