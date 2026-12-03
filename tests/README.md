# Tests

```bash
pytest -q -m "not slow"     # model-free tests, seconds (what CI runs on every push)
pytest -q                   # everything: ~15 min on a laptop GPU, downloads two models
```

**`slow`** marks every test that loads a model (it uses the `lm` fixture). These run once per
model in `MODELS`.

| Variable | Effect |
|---|---|
| `NEUROLENS_MODELS` | comma-separated model list, e.g. `Qwen/Qwen2.5-0.5B-Instruct` |
| `NEUROLENS_BIG_MODELS=1` | also run SmolLM2-1.7B (needs more RAM) |

Llama-3.2 is gated on Hugging Face: accept its license and run `huggingface-cli login`, or
set `NEUROLENS_MODELS` to Qwen only.

**What "parity" means:** `tests/parity/` checks that the captured, rewritten graph returns
the same logits as the stock HF model in fp32. Every other test builds on that.