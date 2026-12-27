import re
from xml.etree import ElementTree

import pytest
import torch

from neurolens.viz import CELL, LABEL, attention_html

SVG = "{http://www.w3.org/2000/svg}"


def test_the_page_shows_the_right_weights(tmp_path):
    """Read every cell back from the file and compare it with the tensor."""
    g = torch.Generator().manual_seed(0)
    tokens = ["<s>", " a&b", "\n", " "]
    pattern = {3: torch.rand(2, 4, 4, generator=g).tril(), 5: torch.rand(2, 4, 4, generator=g).tril()}
    path = attention_html(pattern, tokens, tmp_path / "a.html", heads=[(5, 1), (3, 0)])
    page = ElementTree.fromstring(path.read_text(encoding="utf-8").replace("<!DOCTYPE html>", ""))

    assert [c.text for c in page.iter("figcaption")] == ["layer 5, head 1", "layer 3, head 0"]
    for svg, want in zip(page.iter(f"{SVG}svg"), (pattern[5][1], pattern[3][0])):
        got = torch.zeros(4, 4)
        for r in svg.iter(f"{SVG}rect"):
            row, col = ((int(r.get(a)) - LABEL) // CELL for a in ("y", "x"))
            got[row, col] = float(r.get("fill-opacity"))
            assert r[0].text.endswith(f": {got[row, col]:.3f}")
        assert torch.allclose(got, want, atol=6e-4)
        assert [t.text for t in svg.iter(f"{SVG}text")][::2] == ["<s>", "a&b", "\\n", "␣"]


def test_page_draws_every_head_by_default_and_checks_tokens(tmp_path):
    pattern = {0: torch.eye(3).repeat(4, 1, 1)}
    path = attention_html(pattern, list("abc"), tmp_path / "a.html")
    assert len(re.findall("<svg", path.read_text(encoding="utf-8"))) == 4
    with pytest.raises(ValueError, match="3 positions"):
        attention_html(pattern, list("ab"), tmp_path / "b.html")