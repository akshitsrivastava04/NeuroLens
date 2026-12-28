<p align="center">
  <img src="https://raw.githubusercontent.com/akshitsrivastava04/NeuroLens/main/assets/banner.svg" alt="NeuroLens — mechanistic interpretability by graph rewriting" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache--2.0-00e5ff?style=for-the-badge&labelColor=0b0f1a">
  <img src="https://img.shields.io/badge/python-3.10%2B-39ff8c?style=for-the-badge&labelColor=0b0f1a">
  <img src="https://img.shields.io/badge/hooks-0-ff3df2?style=for-the-badge&labelColor=0b0f1a">
  <img src="https://img.shields.io/badge/torch.compile-fullgraph-b06cff?style=for-the-badge&labelColor=0b0f1a">
</p>

<p align="center"><b>Taps, patches, steering, gradients and lenses — written into the model's graph, not hung on it.</b></p>

<img src="https://raw.githubusercontent.com/akshitsrivastava04/NeuroLens/main/assets/divider.svg" width="100%">

## ▚ What is this

NeuroLens is a research harness for mechanistic interpretability of decoder-only
Hugging Face models. Instead of Python forward hooks, it captures the model once with
`torch.export` and **rewrites the graph**: every read, write and gradient you ask for
becomes part of the program itself.

```
 HF model ──► torch.export ──► find sites ──► insert taps / patches / adds / projections
                                                        │
                    logits + activations ◄── run eager or torch.compile(fullgraph=True)
```

- **Benchmarked against hooks:** the speed of compiled hooks on three models, reading, editing or taking gradients, with every result checked ([benchmark v1](https://github.com/akshitsrivastava04/NeuroLens/blob/main/benchmarks/v1.md)). Hooks added after `torch.compile` are silently ignored ([v0.1 benchmark](https://github.com/akshitsrivastava04/NeuroLens/blob/main/benchmarks/README.md)); NeuroLens has no such trap.

What that buys you:

- **No hooks anywhere in the core.** `grep register_forward_hook src/` returns nothing.
- **Compiles cleanly.** Rewritten programs run under `torch.compile(fullgraph=True)`; a new
  steering vector or patch value is new *data*, not a recompile.
- **Gradients and Jacobians.** Attribution patching, EAP, gradient × input, integrated gradients, J-lens and J++
  all run through the same rewritten graph.
- **Causal checks built in.** Findings can be ablated and re-measured before you trust them.
- **Export to serving.** Steering vectors, ablations, top heads, lenses, probes and layer scores export to [vLLM-Hook](https://github.com/IBM/vLLM-Hook)'s
  config format; steering and ablation reproduce **token-for-token** there (fp32).

<img src="https://raw.githubusercontent.com/akshitsrivastava04/NeuroLens/main/assets/divider.svg" width="100%">

## ▚ Install


```bash
pip install neurolens-interp         
```

From source: `git clone https://github.com/akshitsrivastava04/NeuroLens && pip install -e NeuroLens`

Python 3.10+, PyTorch 2.8+, Transformers 5.4+. Models can be in fp32 or bf16; use fp32 when you need exact numbers. A GPU helps for Jacobian methods; everything runs on CPU.

## ▚ Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from neurolens.core.runtime import Harness
from neurolens.methods.lenses import logit_lens, top_tokens

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
h = Harness(model, tok)

prompt = "The Eiffel Tower is in the city of"

# read: any site, by standard name
logits, acts = h.run(prompt, taps=[(12, "resid_post"), (12, "mlp_out")])

# write: steer, patch or ablate in the same call
d = acts[(12, "resid_post")][0, -1]
steered, _ = h.run(prompt, adds={(12, "resid_post"): (2.0 * d, None)})

# lens: what does each layer "think" the next token is?
_, per_layer = logit_lens(h, prompt)
for layer, lg in per_layer.items():
    print(layer, top_tokens(tok, lg, k=3))
```

**Notebooks:** [how the model picks the right name](https://github.com/akshitsrivastava04/NeuroLens/blob/main/examples/ioi.ipynb) (IOI) and [from a probe to a served model](https://github.com/akshitsrivastava04/NeuroLens/blob/main/examples/probe_to_export.ipynb).

**Sites:** `embed`, `resid_pre`, `attn_out`, `resid_mid`, `mlp_out`, `resid_post` per layer,
plus receiver sites `attn_in`, `mlp_in`, `readout_in` for edge-level work.
Head-level sites `attn_q`, `attn_k`, `attn_v`, `attn_z` (per-head query, key, value and
attention output, shape `(1, heads, T, head_dim)`); patch a single head with
`h.head_mask(T, [head])`. Neuron site `mlp_act` (the input of the MLP's down-projection, shape
`(1, T, n_neurons)`); patch single neurons with `h.neuron_mask(T, [neuron])`.

<img src="https://raw.githubusercontent.com/akshitsrivastava04/NeuroLens/main/assets/divider.svg" width="100%">

**Public API:** the names in `neurolens.__all__` (e.g. `Harness`, `supported_families`,
`activation_stats`, `Cancelled`). Everything else may change between minor versions.
`Harness.structure()` lists a model's parts and every site; long-running calls accept
`progress=` and `cancel=`.

## ▚ Methods

| Read | Write | Gradients | Lenses | Validate / export |
|---|---|---|---|---|
| Activation cache + disk store | Activation patching | Attribution patching (AtP, per site and per head), AtP* (QK fix, GradDrop) | Logit lens | Exact patching vs AtP agreement |
| Direct logit attribution (per layer, head and neuron), max-activating examples | Zero / mean / resample ablation | Edge attribution patching (EAP) | Tuned lens | Direction check vs random baseline |
| Linear probes, control tasks (selectivity), pretrained transcoders | Steering (diff of means) | Gradient × input, saliency, integrated gradients | J-lens (Jacobian) | vLLM-Hook export (steering, ablation, heads, lenses, probes, layer scores), JSON reports |
| Causal tracing (ROME) | Directional ablation, in-graph | Jacobians, LRP rules | J++ (routed experts) | Steering side effects vs random vector |
| Attention patterns with an HTML viewer, per-head outputs | Per-head and per-neuron patching (`head_mask`, `neuron_mask`) | | Patchscopes | Transcoder quality (loss recovered) |

## ▚ Results so far

**J++ vs J-lens** on Qwen2.5-0.5B-Instruct, J-lens readout evaluations: the 345 items the model
answers correctly, 6 tasks, 3 seeds. Every item is scored on held-out data (5 folds); a hit is a
top-10 rank at any layer. Mean over tasks:

| | logit | J-lens | R-lens | J++ (no LRP) | **J++** |
|---|---|---|---|---|---|
| pass@10 | 0.17 | 0.35 | 0.35 | 0.41 | **0.43** |
| pass@100 | 0.35 | 0.58 | 0.53 | **0.62** | 0.60 |

J++ beats the J-lens by **+0.089 pass@10** (95% interval over items: +0.062 to +0.119). The gain comes
from two tasks, order-of-operations (+0.32) and typo correction (+0.14); no difference was detected on
the other four, or overall at pass@100. LRP adds +0.025 at pass@10 and costs 0.022 at pass@100.
Only 13 multihop and 15 multilingual items.

**On Llama-3.2-1B-Instruct:** 353 items, 2 seeds, same setup:

| | logit | J-lens | R-lens | J++ (no LRP) | **J++** |
|---|---|---|---|---|---|
| pass@10 | 0.39 | 0.46 | 0.44 | 0.48 | **0.49** |
| pass@100 | 0.53 | 0.62 | 0.65 | **0.70** | **0.70** |

J++ beats the J-lens by **+0.076 pass@100** (+0.045 to +0.109), with gains on multihop, association,
multilingual and poetry, and by +0.032 pass@10 (+0.003 to +0.061), mostly from typo correction, where the
plain logit lens is as good. It also beats the R-lens on both. LRP makes no measurable difference here, and
Qwen's order-of-operations gain does not carry over. Only 17 to 23 items in each of multihop, multilingual
and order-of-operations. Reproduce both with [`examples/jpp_lens_eval.py`](https://github.com/akshitsrivastava04/NeuroLens/blob/main/examples/jpp_lens_eval.py).

**Tuned lens** on Qwen2.5-0.5B-Instruct: held-out KL to the final output is lower than the logit lens at
**23/23 layers** (e.g. layer 0: 12.7 → 4.3 nats).

**vLLM-Hook export:** a steering vector found in NeuroLens and served by vLLM-Hook's steer
worker produces the identical greedy continuation, token for token (fp32, eager).
Exported lenses and probes read the same there too: probabilities within 2e-3 (Qwen2.5-0.5B, fp32).
See [`examples/probe_to_vllm_hook.py`](https://github.com/akshitsrivastava04/NeuroLens/blob/main/examples/probe_to_vllm_hook.py).

<img src="https://raw.githubusercontent.com/akshitsrivastava04/NeuroLens/main/assets/divider.svg" width="100%">

## ▚ Supported models

| Family | Tested on | Status |
|---|---|---|
| Qwen2 / Qwen2.5 | Qwen2.5-0.5B-Instruct | ✅ supported, CI |
| Qwen3 (dense) | Qwen3-0.6B | ✅ supported, CI |
| Llama 2 / 3.x and `llama`-type models | Llama-3.2-1B-Instruct, SmolLM2-1.7B | ✅ supported, CI |
| Mistral | TinyMistral-248M; tiny random-weight model in CI | ✅ supported; `attention_pattern` and the QK scores are wrong for prompts longer than the attention window (fix planned for v0.3) |
| GPT-2 | gpt2 (124M) | ✅ supported, CI (LRP included; J++ weight search needs an RMSNorm head) |
| Gemma 3 (text) | gemma-3-270m | ✅ supported (LRP / J++ not available) |
| Gemma 2 | gemma-2-2b | ✅ supported, load with `attn_implementation="eager"` (LRP / J++ not available) |

**Hardware:** x86-64 and aarch64 (CPU) tested in CI. NVIDIA Jetson / CUDA on ARM is untested: if you have a board, run `python scripts/device_report.py` and paste the output in an issue.

Adding a family with the same layout is one line:

```python
from neurolens.adapters import register_adapter, LLAMA_LIKE
register_adapter("mistral", LLAMA_LIKE)
```

## ▚ Tests

```bash
pip install -e ".[dev]"
pytest -q            # parity vs stock HF, plus every method, on Qwen and Llama
```

Every method is checked against an independent reference: stock HF forwards, autograd,
finite differences, exact patching, or the published formula.
Measured errors per model, eager and compiled: [parity report](https://github.com/akshitsrivastava04/NeuroLens/blob/main/docs/parity.md).

<img src="https://raw.githubusercontent.com/akshitsrivastava04/NeuroLens/main/assets/divider.svg" width="100%">

## ▚ Roadmap

- **v0.1** — hook-free core, Qwen + Llama.
- **v0.2** — this release: head-level sites, GPT-2 and Gemma adapters, integrated gradients, AtP\*,
  probe control tasks, J++ evaluation at larger scale.
- **v0.3** — circuit extraction and faithfulness metrics, causal scrubbing, DAS,
  attribution graphs; attention patterns beyond the window of sliding-window models.

## ▚ Acknowledgements and license

NeuroLens is an independent implementation built on published methods: see
[ACKNOWLEDGEMENTS.md](https://github.com/akshitsrivastava04/NeuroLens/blob/main/ACKNOWLEDGEMENTS.md). Apache-2.0, see [LICENSE](https://github.com/akshitsrivastava04/NeuroLens/blob/main/LICENSE).