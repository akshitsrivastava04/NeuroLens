# Contributing to NeuroLens

Thanks for helping. Issues and pull requests are welcome, from small doc fixes to new methods.

## 1. Set up
- [ ] Fork the repo and clone your fork
- [ ] `pip install -e ".[dev]"`
- [ ] `pytest -q -m "not slow"` passes (seconds, no downloads)

## 2. Before you write code
- [ ] For a new method or model family, open an issue first so we can agree on the design
- [ ] Read the ground rules below

### Ground rules
1. **No forward hooks in `src/`.** Reads, writes and gradients go through graph rewriting
   (`core/rewrite.py`). Hooks are fine *inside tests*, as an independent reference.
2. **Every method is tested against an independent reference:** stock HF forward, autograd,
   finite differences, exact patching, or the published formula.
3. **Runs on Qwen and Llama.** Tests that load a model use the `lm` fixture and run on both
   families automatically (see [tests/README.md](tests/README.md)).
4. **Credit sources** in `ACKNOWLEDGEMENTS.md`.

## 3. Open a pull request
The PR template has a checklist and an optional **credit** section, where you choose to be
named (with optional affiliation), listed by GitHub handle, or not listed at all.

- [ ] One topic per PR
- [ ] Template checklist filled in
- [ ] CI is green (model-free tests and lint)

Maintainers run the full model suite before merging. PRs are squash-merged.

## Guides
- Adding a model family: [docs/adding-an-adapter.md](docs/adding-an-adapter.md)
- Running tests: [tests/README.md](tests/README.md)

## Credit and privacy
Contributors are listed in [CONTRIBUTORS.md](CONTRIBUTORS.md) as they choose in their PR.
Your GitHub username and commits are public on GitHub either way; to keep your email
private, use GitHub's noreply address.