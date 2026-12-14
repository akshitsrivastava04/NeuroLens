import pytest

from neurolens.adapters import get_adapter
from neurolens.core.lrp import RLENS
from neurolens.core.runtime import Harness


def test_lrp_refuses_non_rms_families(lm):
    tok, model = lm
    if get_adapter(model).norm == "rms":
        pytest.skip("RMSNorm family: LRP supported")
    h = Harness(model, tok)
    with pytest.raises(NotImplementedError):
        h.run_with_grad("The capital of India is", [(0, "resid_post")],
                        lambda lg: lg[0, -1].sum(), lrp=RLENS)