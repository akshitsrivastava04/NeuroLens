import pytest 
import torch 
from transformers import AutoModelForCausalLM, AutoTokenizer
import gc
import os

MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
]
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
    