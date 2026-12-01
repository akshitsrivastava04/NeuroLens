import pytest 
import torch 
from transformers import AutoTokenizer, AutoModelForCausalLM
from interp_harness.core.runtime import Harness

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # fits a 6 GB GPU in fp32
PROMPT = "The capital of India is"
GPU_ATOL = 1e-2 

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

def test_gpu_matches_cpu_and_grads_work():
    tok = AutoTokenizer.from_pretrained(MODEL)
    cpu_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    gpu_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to("cuda")

    cpu, gpu = Harness(cpu_model, tok), Harness(gpu_model, tok)
    site = (gpu.n_layers // 2, "resid_post")

    c_logits, c_acts = cpu.run(PROMPT, taps=[site])
    g_logits, g_acts = gpu.run(PROMPT, taps=[site])

    assert g_logits.device.type == "cuda"
    assert (g_logits.cpu() - c_logits).abs().max() < GPU_ATOL
    assert (g_acts[site].cpu() - c_acts[site]).abs().max() < GPU_ATOL

    _, _, grads = gpu.run_with_grad(PROMPT, [site], lambda logits: logits[0, -1].max())
    assert grads[site].device.type == "cuda"

    del gpu_model
    torch.cuda.empty_cache()