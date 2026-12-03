# Examples

Each script runs on its own: `python examples/<name>.py --help` lists the options.
All default to Qwen2.5-0.5B-Instruct (ungated; ~1 GB download).

| Script | What it shows | Runtime |
|---|---|---|
| [`probe_to_vllm_hook.py`](probe_to_vllm_hook.py) | Find a steering direction, export it, serve it in vLLM-Hook; `--compare --fp32` checks the outputs match token for token | ~2 min, GPU + vLLM-Hook |
| [`causal_trace.py`](causal_trace.py) | Causal tracing (ROME): which layers and tokens carry a fact | ~3 min GPU, longer on CPU |
| [`jpp_lens_eval.py`](jpp_lens_eval.py) | Fit a J++ lens, compare with logit lens and R-lens on the J-lens readout evals (needs jpp_lens eval data, `pip install neuro-lens[examples]`) | ~25 min GPU; `--n-fit 16` ~5 min |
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