import torch
from neurolens.utils.tokens import first_token
from neurolens.adapters import get_adapter
from neurolens.core.runtime import Harness
from neurolens.grad.attribution import attribution_patching, logit_diff

CLEAN, CORRUPT = "The Capital of India is", "The Capital of Spain is"

def _id(tok, word):
    return first_token(tok, word)

def test_site_grads_match_hf_autograd(lm):
    tok, model = lm 
    h = Harness(model, tok)
    n = h.n_layers
    sites = [(i, "resid_post") for i in (0, n // 2, n-2)]
    target = _id(tok, " New")  
    metric = lambda logits: logits[0, -1, target]

    value, _, grads = h.run_with_grad(CLEAN, sites, metric)

    enc = tok(CLEAN, return_tensors="pt")
    embeds = get_adapter(model).module(model, "embed")(enc["input_ids"]).detach().requires_grad_(True)
    out = model(inputs_embeds=embeds, attention_mask=enc["attention_mask"], use_cache=False, output_hidden_states=True)
    ref_value = out.logits[0, -1, target]
    refs = torch.autograd.grad(ref_value, [out.hidden_states[i+1] for i, _ in sites])

    assert abs(value.item() - ref_value.item()) < 1e-3
    for s, ref in zip(sites, refs):
        err = (grads[s] - ref).abs().max()
        assert err <= 1e-3 * ref.abs().max() + 1e-6, (s, err.item())

def test_atp_is_zero_where_prompts_agree(lm):
    tok, model = lm 
    h = Harness(model, tok)
    sites = [(i, "resid_post") for i in range(h.n_layers)]
    metric = logit_diff(_id(tok, " New"), _id(tok, " Madrid"))

    scores = attribution_patching(h, CLEAN, CORRUPT, sites, metric)

    c = tok(CLEAN, return_tensors="pt")["input_ids"][0]
    x = tok(CORRUPT, return_tensors="pt")["input_ids"][0] 
    first_diff = (c != x).nonzero()[0].item()
    for s, sc in scores.items():
        assert sc.shape == (len(c), )
        assert sc[:first_diff].abs().max() < 1e-6, s 
    assert max(sc[first_diff:].abs().max() for sc in scores.values()) > 1e-3

     
