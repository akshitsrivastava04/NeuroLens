# Adding a model family

NeuroLens finds sites by module name, via an `Adapter`. How much work a new family needs
depends on how different it is from Llama.

## Tier 1: same layout, same names (e.g. Mistral, Qwen3 dense)

```python
from neurolens.adapters import register_adapter, LLAMA_LIKE
register_adapter("mistral", LLAMA_LIKE)
```

## Tier 2: same layout, different names

Describe where the parts live:

```python
from neurolens.adapters import Adapter, register_adapter
register_adapter("internlm2", Adapter(
    attn="attention", mlp="feed_forward",
    attn_norm="attention_norm", mlp_norm="ffn_norm",
    embed="model.tok_embeddings", unembed="output"))
```

`mlp_down` names the MLP's down-projection (default `down_proj`). The neuron site `mlp_act` and
`Harness.structure()` need it.

## Tier 3: different architecture

Post-sublayer norms (OLMo-2, Gemma 2/3), `(1 + w)` RMSNorm or embedding scaling (Gemma),
logit or residual multipliers (Granite), parallel attention + MLP (GPT-NeoX, Falcon), or
MoE MLPs need changes beyond names: site detection, receivers, and readout. Open an issue first.

## Checklist for a PR

1. Register the adapter in `src/neurolens/adapters/base.py` (`_REGISTRY`).
2. Add a small checkpoint of the family to `MODELS` in `tests/conftest.py`.
3. Run the full suite on it: `NEUROLENS_MODELS=<repo/model> pytest -q`. The parity test
   (`tests/parity/`) must pass: harness logits equal stock HF logits.
4. Update the "Supported models" table in the README.
5. Run `python scripts/parity_report.py <repo/model>` and commit the updated `docs/parity.json` and `docs/parity.md`.
