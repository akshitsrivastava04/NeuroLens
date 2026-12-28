# Parity report

How closely NeuroLens reproduces the stock Hugging Face model. Each number is the largest error found,
relative to the largest reference value, as *eager / compiled*. fp32 can represent about 7 digits, so
about 1e-07 is rounding; bf16 only about 2, so 1e-02 is rounding there. *exact* means every bit is the same.
**Bold** is above the tolerance. Models are in fp32 unless marked bf16.

| Model | Forward | Activation | Gradient | Patching | Ablation | Compiled vs eager |
|---|---|---|---|---|---|---|
| Locutusque/TinyMistral-248M | exact / 6e-07 | exact / 1e-06 | exact / 1e-06 | exact / 6e-07 | exact / 5e-07 | 1e-06 |
| Qwen/Qwen2.5-0.5B-Instruct | exact / 5e-06 | exact / 3e-05 | exact / 2e-04 | exact / 4e-06 | exact / 3e-06 | 2e-04 |
| Qwen/Qwen2.5-0.5B-Instruct (bf16) | exact / 6e-02 | **exact / 5e-01** | **6e-02 / 2e-01** | exact / 6e-02 | exact / 6e-02 | **5e-01** |
| Qwen/Qwen3-0.6B | exact / 2e-06 | exact / 5e-06 | exact / 1e-05 | exact / 2e-06 | exact / 2e-06 | 1e-05 |
| google/gemma-2-2b | exact / 2e-05 | exact / 2e-06 | exact / 4e-06 | exact / 1e-06 | exact / 2e-06 | 4e-06 |
| google/gemma-3-270m | exact / 1e-06 | exact / 2e-06 | exact / 4e-06 | exact / 1e-06 | exact / 8e-07 | 4e-06 |
| google/gemma-3-270m (bf16) | exact / 3e-02 | exact / 4e-02 | 2e-02 / 5e-02 | exact / 2e-02 | exact / 3e-02 | 4e-02 |
| meta-llama/Llama-3.2-1B-Instruct | exact / 9e-07 | exact / 2e-06 | exact / 2e-06 | exact / 7e-07 | exact / 1e-06 | 2e-06 |
| meta-llama/Llama-3.2-1B-Instruct (bf16) | exact / 1e-02 | exact / 5e-02 | 2e-02 / 6e-02 | exact / 1e-02 | exact / 1e-02 | 6e-02 |
| openai-community/gpt2 | exact / 9e-07 | exact / 4e-06 | exact / 5e-06 | exact / 5e-07 | exact / 6e-07 | 5e-06 |

## What is checked

| Check | Compared | Tolerance |
|---|---|---|
| Forward | logits, for 3 prompt lengths | 1e-04 (bf16: 8e-02) |
| Activation | `resid_post`, `attn_out`, `mlp_out`, `mlp_act` and `attn_z` at every layer | 1e-04 (bf16: 8e-02) |
| Gradient | gradient of a logit difference at `resid_post`, `attn_out` and `mlp_out`, every layer | 1e-03 (bf16: 8e-02) |
| Patching | logits after patching another prompt's activation in at the last token | 1e-04 (bf16: 8e-02) |
| Ablation | logits after setting `attn_out` or `mlp_out` to zero | 1e-04 (bf16: 8e-02) |
| Compilation | compiled NeuroLens against eager NeuroLens: logits, activations and gradients | 1e-03 (bf16: 8e-02) |

The reference is the stock model with ordinary forward hooks and autograd. Eager patching and ablation cover
every layer; compiled covers one site of each kind, because every site compiles its own program.

Qwen2.5 is bold in bf16 because the reference itself is imprecise there: at layer 22, `mlp_out` of the stock
eager bf16 model is 52% off fp32, while the stock compiled model and compiled NeuroLens are both 15% off.

## Where it was measured

| Model | Device | torch | transformers | NeuroLens | Date |
|---|---|---|---|---|---|
| Locutusque/TinyMistral-248M | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-27 |
| Qwen/Qwen2.5-0.5B-Instruct | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-27 |
| Qwen/Qwen2.5-0.5B-Instruct (bf16) | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-28 |
| Qwen/Qwen3-0.6B | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-27 |
| google/gemma-2-2b | Tesla T4 | 2.16.0+cu132 | 5.20.2 | 0.1.1 | 2026-12-27 |
| google/gemma-3-270m | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-27 |
| google/gemma-3-270m (bf16) | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-28 |
| meta-llama/Llama-3.2-1B-Instruct | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-27 |
| meta-llama/Llama-3.2-1B-Instruct (bf16) | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-28 |
| openai-community/gpt2 | CPU (x86_64) | 2.13.0+cu130 | 5.17.0 | 0.1.1 | 2026-12-27 |

Reproduce one row with `python scripts/parity_report.py <model>`.
