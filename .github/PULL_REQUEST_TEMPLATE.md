L## What this PR does
<!-- One or two sentences. Link the issue if there is one: Closes #123 -->

## Type
- [ ] Bug fix
- [ ] New method
- [ ] New model family (adapter)
- [ ] Docs / examples
- [ ] Other:

## Checklist
- [ ] No forward hooks in `src/` (hooks are fine inside tests, as a reference)
- [ ] Tests added, checked against an **independent reference** (stock HF, autograd,
      finite differences, exact patching, or the published formula)
- [ ] `pytest -q -m "not slow"` passes
- [ ] Model tests pass on Qwen (and Llama if you can access it): `pytest -q`
- [ ] New method credited in `ACKNOWLEDGEMENTS.md` (paper, and code if you followed one)
- [ ] Docs / README / examples updated if behaviour changed

## How I tested it
<!-- Commands you ran, models, GPU/CPU, anything surprising. -->

## Credit (optional)
How would you like to be credited in `CONTRIBUTORS.md` and release notes?

- [ ] Name me as written below
- [ ] Use my GitHub handle only
- [ ] Don't list me (stay anonymous)

Name:
Affiliation (optional):
Link (optional, e.g. website or Scholar):

<!-- Your GitHub username and commit metadata are always public on GitHub. "Don't list me"
means you won't be named in CONTRIBUTORS.md, the README or papers. To keep your email
private, use GitHub's noreply address: Settings → Emails → "Keep my email address private". -->