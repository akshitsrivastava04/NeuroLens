# Examples

Each script runs on its own: `python examples/<name>.py --help` lists the options.
All default to Qwen2.5-0.5B-Instruct (ungated; ~1 GB download).

| Script | What it shows | Runtime |
|---|---|---|
| [`ioi.ipynb`](ioi.ipynb) | Notebook: how Qwen2.5 picks the right name in "John gave a drink to ...", with logit attribution, attention, patching and edges; the estimates are checked against exact patching | a few minutes, GPU or CPU |
| [`probe_to_export.ipynb`](probe_to_export.ipynb) | Notebook: train a probe, check that it has not just memorised words, turn it into a steering vector, measure the side effects, and export both for vLLM-Hook | a few minutes, GPU or CPU |
| [`probe_to_vllm_hook.py`](probe_to_vllm_hook.py) | Find a steering direction, export it, serve it in vLLM-Hook; `--compare --fp32` checks the outputs match token for token | ~2 min, GPU + vLLM-Hook |
| [`check_vllm_hook_export.py`](check_vllm_hook_export.py) | Export a steering vector, a directional ablation, the top attention heads, a lens, a probe or the top layers, serve them in vLLM-Hook, and check they do the same there | ~2 min each, GPU + vLLM-Hook |
| [`causal_trace.py`](causal_trace.py) | Causal tracing (ROME): which layers and tokens carry a fact; `--check` compares subjects | ~3 min GPU, longer on CPU |
| [`attention_viewer.py`](attention_viewer.py) | Draw the attention of the heads that matter most for an answer, as an HTML page | ~1 min, CPU |
| [`jpp_lens_eval.py`](jpp_lens_eval.py) | Fit J++ lenses and compare them with the logit lens, J-lens and R-lens on the J-lens readout evals: held-out scores for every item, with 95% intervals (needs jpp_lens eval data, `pip install neurolens-interp[examples]`) | a few hours on a laptop GPU; resumes after an interruption |
## probe_to_vllm_hook.py

Run from a vLLM-Hook checkout, which resolves config paths against the working directory:

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn python path/to/examples/probe_to_vllm_hook.py --compare --fp32
```

Expected last line: `match: True`. If FlashInfer fails to JIT-compile its sampler on your
CUDA toolkit, add `VLLM_USE_FLASHINFER_SAMPLER=0`.

## causal_trace.py

```bash
python examples/causal_trace.py
```

On Qwen2.5-0.5B, the strongest restores for "The Eiffel Tower is in the city of" are the
residual stream at the last token in late layers, and attention around layers 13–17 at the
last token, which carries the fact to the output position.