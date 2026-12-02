"""Block diagrams as inline SVG: each box shows a function and its dimension only ("Linear", "55 -> 512");
parameters, settings and equations go in the detail shown when the box is clicked (HTML, LaTeX allowed). Dashed
boxes mark training-only steps."""

from __future__ import annotations

from .components import esc

_CHAR = 8.6  # approximate width of one character at 15 px (serif), for box sizes


def flow(steps, *, ident: str = "flow", gap: int = 34, height: int = 58, caption: str = "") -> str:
    """Left-to-right chain of boxes. ``steps``: dicts with ``label`` and optionally ``dim``, ``detail`` (HTML shown
    on click), ``dashed``; or (label, dim) tuples."""
    steps = [s if isinstance(s, dict) else dict(zip(("label", "dim"), s)) for s in steps]
    if not steps:
        raise ValueError("flow: no steps")
    widths = [max(len(str(s["label"])) * _CHAR, len(str(s.get("dim", ""))) * _CHAR * 0.85) + 28 for s in steps]
    x, boxes, arrows, details = 2.0, [], [], []
    y0 = 6
    for i, (s, w) in enumerate(zip(steps, widths)):
        cls = "box" + (" dash" if s.get("dashed") else "")
        dim = s.get("dim", "")
        ty = y0 + (height / 2 + 5 if not dim else height / 2 - 4)
        text = f"<text class='t' x='{x + w / 2:.1f}' y='{ty:.1f}' text-anchor='middle'>{esc(s['label'])}</text>"
        if dim:
            pos = f"x='{x + w / 2:.1f}' y='{y0 + height / 2 + 15:.1f}'"
            text += f"<text class='d' {pos} text-anchor='middle'>{esc(dim)}</text>"
        title = f"<title>{esc(s['label'])}{(' (' + esc(dim) + ')') if dim else ''}</title>"
        rect = f"<rect x='{x:.1f}' y='{y0}' width='{w:.1f}' height='{height}' rx='7'/>"
        boxes.append(f"<g class='{cls}' data-i='{i}'>{title}{rect}{text}</g>")
        if i < len(steps) - 1:
            xa, xb, ym = x + w + 3, x + w + gap - 3, y0 + height / 2
            arrows.append(
                f"<path class='arr' d='M{xa:.1f},{ym:.1f} L{xb:.1f},{ym:.1f}' marker-end='url(#{esc(ident)}-head)'/>"
            )
        if s.get("detail"):
            details.append(f"<div class='crs-flow-d' data-i='{i}' hidden><b>{esc(s['label'])}</b>: {s['detail']}</div>")
        x += w + gap
    total = x - gap + 4
    marker = (
        f"<defs><marker id='{esc(ident)}-head' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
        "orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='#56616d'/></marker></defs>"
    )
    svg = (
        f"<svg viewBox='0 0 {total:.0f} {height + 12}' width='{total:.0f}' role='img' aria-label='block diagram'>"
        f"{marker}{''.join(arrows)}{''.join(boxes)}</svg>"
    )
    cap = f"<p class='hint'>{caption}</p>" if caption else ""
    hint = "<p class='hint'>Click a box for its settings.</p>" if details else ""
    return f"<div class='crs-flow' id='{esc(ident)}'>{svg}{''.join(details)}{cap}{hint}</div>"
