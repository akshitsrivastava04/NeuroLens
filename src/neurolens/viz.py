"""Attention patterns as one self-contained HTML page: no scripts, no extra dependencies."""

from html import escape
from pathlib import Path

CELL, LABEL = 16, 90         

STYLE = """body { font: 13px sans-serif; background: #f6f5f2; color: #1b1b29; margin: 24px }
main { display: flex; flex-wrap: wrap; gap: 24px } figure { margin: 0 } svg text { font: 11px monospace }"""


def _head_svg(weights, names):
    """One head as an SVG: row = the token that reads, column = the token it reads from."""
    size = LABEL + CELL * len(names)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}">']
    for i, name in enumerate(names):
        mid = LABEL + CELL * i + CELL * 0.7
        out.append(f'<text x="{LABEL - 4}" y="{mid}" text-anchor="end">{name}</text>')
        out.append(f'<text transform="translate({mid} {LABEL - 4}) rotate(-90)">{name}</text>')
    for i, row in enumerate(weights):
        for j, w in enumerate(row[:i + 1]):                   
            out.append(f'<rect x="{LABEL + CELL * j}" y="{LABEL + CELL * i}" width="{CELL}" height="{CELL}" '
                       f'fill="#1b1b29" fill-opacity="{w:.3f}" stroke="#e4e2dc">'
                       f'<title>{names[i]} reads {names[j]}: {w:.3f}</title></rect>')
    return "".join(out) + "</svg>"


def attention_html(pattern, tokens, path, heads=None, title="Attention patterns"):
    """Draw attention_pattern's {layer: (heads, T, T)} to an HTML file and return its path.

    tokens: the T token strings. heads: [(layer, head), ...] to draw, in that order; default all.
    Darker = more attention; hover over a cell for its value.
    """
    names = [escape(t.replace("\n", "\\n").strip(" ")[:12] or "␣") for t in tokens]
    if heads is None:
        heads = [(l, i) for l, p in pattern.items() for i in range(len(p))]
    figures = []
    for l, i in heads:
        p = pattern[l][i]
        if p.shape != (len(names), len(names)):
            raise ValueError(f"layer {l} has {p.shape[-1]} positions, but there are {len(names)} tokens")
        figures.append(f"<figure><figcaption>layer {l}, head {i}</figcaption>{_head_svg(p.tolist(), names)}</figure>")
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/><title>{escape(title)}</title>'
            f"<style>{STYLE}</style></head><body><h1>{escape(title)}</h1>"
            f"<p>Rows read, columns are read from. Darker = more attention.</p><main>{''.join(figures)}</main></body></html>")
    Path(path).write_text(page, encoding="utf-8")
    return Path(path)