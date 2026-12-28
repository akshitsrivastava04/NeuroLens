# Benchmarks

- **[Benchmark v1](v1.md)**: stock HF, hooks and NeuroLens doing ten kinds of work on three models. Script: `bench_v1.py`, raw numbers: `v1.json`.
- **The v0.1 benchmark**, below: what happens when hooks are added after compiling.

# Benchmark: forward hooks vs graph rewriting

`hooks_vs_rewrite.py` runs the same work four ways on the same model and checks every result
against uncompiled forward hooks (HF's own behaviour).

**Setup:** Qwen2.5-0.5B-Instruct, fp32, 90-token prompt, batch 1, no KV cache.
RTX 4050 Laptop GPU, torch 2.13. Median of 30 calls after 5 warm-up calls.

| Scenario | hooks (eager) | hooks, compiled *before* adding them | hooks, recompiled after each change | NeuroLens (eager) | NeuroLens (compiled) |
|---|---|---|---|---|---|
| plain forward | ✓ | ✓ | ✓ | ✓ | ✓ |
| tap all 24 layers | ✓ | **✗ silently ignored** | ✓ | ✓ | ✓ |
| steer one layer | ✓ | **✗ silently ignored** | ✓ | ✓ | ✓ |
| steer, new vector each call | ✓ | **✗ silently ignored** | ✓, no recompile | ✓ | ✓, no recompile |
| median latency | noisy (26–40 ms) | ~24.5 ms | ~24.5 ms | ~26.5 ms | ~24.5 ms |

## Findings
- **Speed and memory are the same** for compiled hooks and compiled NeuroLens (within about 1 ms and 60 MB).
- **Hooks registered after `torch.compile` are silently ignored:** no taps, no steering, no
  error. Combining hooks with compile requires recompiling after every hook change.
- **NeuroLens is correct in every configuration** without that discipline: interventions are part
  of the compiled program, and a new steering vector is new input data (0 new graphs).
- First-call (compile) times depend on Inductor's cache and are not compared here.

Raw numbers: [`results.json`](results.json). Re-run: `python benchmarks/hooks_vs_rewrite.py`.