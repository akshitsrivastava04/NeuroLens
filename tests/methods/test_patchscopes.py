import torch 

from neurolens.core.runtime import Harness
from neurolens.methods.lenses import logit_lens
from neurolens.methods.patchscopes import DESCRIBE, IDENTITY, patchscope

SOURCE = "The India gate is in the city of New Delhi"

def _hf_patchscope(h, l_from, l_to, steps): 
    """Stock HF: a hook from the read, a hook for the write, greedy decoding"""

    ids, mask = h._encode(SOURCE)
    seen = {}
    block = h.model.get_submodule(f"{h.adapter.layers}.{l_from}")
    first = lambda out: out[0] if isinstance(out, tuple) else out 
    handle = block.register_forward_hook(lambda m, i, o: seen.update(x=first(o)[0, -2].clone()))
    h.model(input_ids=ids, attention_mask=mask, use_cache=False)
    handle.remove()

    ids, _ = h._encode(DESCRIBE)
    at = ids.shape[1] - 1

    def write(m, i, o): 
        x = first(o).clone()
        x[0, at] = seen["x"]
        return (x, *o[1:]) if isinstance(o, tuple) else x

    handle = h.model.get_submodule(f"{h.adapter.layers}.{l_to}").register_forward_hook(write)
    rows = []
    try: 
        for _ in range(steps):
            lg = h.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[:, -1]
            rows.append(lg)
            ids = torch.cat([ids, lg.argmax(-1, keepdim=True)], 1)
    finally:
        handle.remove()
    return rows, ids[0, at + 1:].tolist()

def _stop(model): 
    eos = model.generation_config.eos_token_id
    return eos if isinstance(eos, (list, tuple)) else [eos]

@torch.no_grad()
def test_matches_hf_hooks(lm):
    tok, model = lm
    h = Harness(model, tok)
    l, to = h.n_layers // 2, 1
    got = patchscope(h, SOURCE, layers=[l], source_pos=-2, target_layer=to, max_new_tokens=3)[l]
    rows, ids = _hf_patchscope(h, l, to, 3)
    assert torch.allclose(got["logits"], rows[0], atol=1e-3 * rows[0].abs().max().item())
    assert got["ids"] == ids[:len(got["ids"])]
    assert len(got["ids"]) == 3 or ids[len(got["ids"])] in _stop(model)


def test_last_target_layer_is_the_logit_lens(lm):
    """Writing into the last layer leaves only the final norm and unembedding: the logit lens."""
    tok, model = lm
    h = Harness(model, tok)
    layers = [0, h.n_layers // 2, h.n_layers - 1]
    got = patchscope(h, SOURCE, layers=layers, target_layer=-1, max_new_tokens=1)
    _, lens = logit_lens(h, SOURCE, layers)
    for l in layers:
        assert torch.allclose(got[l]["logits"], lens[l], atol=1e-3 * lens[l].abs().max().item()), l


def test_own_state_changes_nothing(lm):
    """Source prompt = target prompt, same place: the patched run is the plain run."""
    tok, model = lm
    h = Harness(model, tok)
    plain = h.run(IDENTITY)[0][:, -1]
    got = patchscope(h, IDENTITY, target=IDENTITY, layers=[1, h.n_layers // 2], max_new_tokens=1)
    for r in got.values():
        assert torch.allclose(r["logits"], plain, atol=1e-3 * plain.abs().max().item())


def test_transform_and_other_model(lm):
    tok, model = lm
    h = Harness(model, tok)
    a = patchscope(h, SOURCE, layers=[1], max_new_tokens=1)[1]["logits"]
    same = patchscope(h, SOURCE, layers=[1], max_new_tokens=1, source_h=Harness(model, tok))[1]["logits"]
    changed = patchscope(h, SOURCE, layers=[1], max_new_tokens=1, transform=lambda x: -x)[1]["logits"]
    assert torch.equal(a, same) and not torch.allclose(a, changed, atol=1e-3)


def test_token_ids_as_prompt(lm):
    tok, model = lm
    h = Harness(model, tok)
    ids = tok(SOURCE, return_tensors="pt")["input_ids"]
    text = h.run(SOURCE)[0]
    assert torch.equal(h.run(ids)[0], text) and torch.equal(h.run(ids[0])[0], text)

