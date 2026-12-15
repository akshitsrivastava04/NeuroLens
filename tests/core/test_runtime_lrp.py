import torch
import pytest 
from neurolens.core.lrp import RLENS
from neurolens.core.runtime import Harness
from neurolens.adapters import get_adapter

PROMPT = "The Eiffel Tower is in the city of"

pytestmark = pytest.mark.needs_lrp

def test_run_passes_lrp_and_keeps_forward(lm):
    tok, model = lm
    if get_adapter(model).norm != "rms":
        pytest.skip("LRP rules are implemented for RMSNorm families only")
    h = Harness(model, tok)
    with torch.no_grad():
        ref, _ = h.run(PROMPT)
        n = len(h._programs)
        lg, _ = h.run(PROMPT, lrp=RLENS)
    assert len(h._programs) == n + 1                 
    assert torch.allclose(lg, ref, atol=1e-5 * ref.abs().max().item())   