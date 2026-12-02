"""Markdown to HTML with the LaTeX left intact for MathJax (math spans are swapped out before the markdown parser sees
them, so ``_ * | \\`` inside $...$ survive, also in table cells). Needs mistune >= 3 or markdown-it-py."""

from __future__ import annotations

import html
import re

#: $$...$$, \[...\], \(...\), and $...$ (not \$, no space just inside the delimiters)
MATH = re.compile(
    r"(?<!\\)\$\$.+?(?<!\\)\$\$|\\\[.+?\\\]|\\\(.+?\\\)|(?<![\\$])\$(?=\S)(?:[^$\n]|\n(?!\n))+?(?<![\s\\])\$", re.S
)


def protect_math(text: str) -> tuple[str, dict[str, str]]:
    """Math spans replaced by plain tokens; returns the text and {token: escaped span}."""
    spans: dict[str, str] = {}

    def swap(m: re.Match) -> str:
        key = f"CRSMATH{len(spans)}X"
        spans[key] = html.escape(m.group(0), quote=False)
        return key

    return MATH.sub(swap, text), spans


def restore_math(text: str, spans: dict[str, str]) -> str:
    for key in sorted(spans, key=len, reverse=True):  # CRSMATH10X before CRSMATH1X
        text = text.replace(key, spans[key])
    return text


def markdown(text: str, *, math: bool = True) -> str:
    """Render markdown (tables, strikethrough, footnotes) to HTML; raw HTML in the source is kept."""
    src, spans = protect_math(text) if math else (text, {})
    try:
        import mistune

        out = mistune.create_markdown(escape=False, plugins=["table", "strikethrough", "footnotes", "url"])(src)
    except ImportError:
        try:
            from markdown_it import MarkdownIt
        except ImportError as err:
            raise ImportError("coruscant.pages markdown needs mistune >= 3 or markdown-it-py") from err
        out = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"]).render(src)
    return restore_math(out, spans)
