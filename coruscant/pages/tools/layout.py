"""The page shell: one template (templates/page.html) with the coruscant stylesheet and script inlined, fonts, MathJax
and (optionally) Plotly. Pure: builds a string, writes nothing (see publish.py)."""

from __future__ import annotations

import string

from . import theme
from .components import esc

REDIRECT_MARK = "<!-- coruscant.pages redirect -->"


def _template(name: str) -> string.Template:
    return string.Template((theme.TEMPLATES / name).read_text())


def page(
    title: str,
    body: str,
    *,
    subtitle: str = "",
    nav: str = "",
    brand: str = "",
    crumbs: str = "",
    meta=(),
    stamp: str = "",
    fonts: str | None = None,
    font: str = "serif",
    mathjax: bool = True,
    macros: dict | None = None,
    plotly: bool = False,
    head: str = "",
    toc: bool = True,
    wide: bool = False,
    description: str = "",
    lang: str = "en",
    tab_title: str | None = None,
) -> str:
    """A complete HTML page.

    title: the h1 (HTML allowed; the browser tab gets ``tab_title`` or the title without markup).
    subtitle: one line under the title. meta: (label, value) chips under the title (data version, sample, date).
    nav / brand / crumbs: HTML of the top bar (see components.navbar) and of a breadcrumb line above the title.
    stamp: footer provenance (components.stamp). fonts: None (system serif fallbacks), "embed" (base64 subsets, for
    self-contained pages) or @font-face CSS (Site.page() passes links to installed subsets). font: "serif" (Computer
    Modern, as the figures) or "sans". mathjax / macros: LaTeX. plotly: load Plotly.js. head: extra head HTML.
    toc: 'On this page' sidebar built from the h2 headings (wide screens). wide: wider text column.
    """
    if fonts == "embed":
        fonts = theme.font_css_embedded()
    frameworks = (theme.mathjax(macros) if mathjax else "") + (theme.plotly() if plotly else "")
    chips = "".join(f"<span class='crs-chip'>{k} <b>{v}</b></span>" for k, v in meta)
    plain = tab_title or _strip(title)
    values = dict(
        lang=esc(lang),
        title=esc(plain),
        description=f'\n<meta name="description" content="{esc(description)}">' if description else "",
        fonts=fonts or "",
        vars=theme.css_vars(font),
        css=theme.static("pages.css"),
        frameworks=frameworks,
        head=head,
        body_class="crs" + (" crs-wide" if wide else ""),
        brand=f"<span class='crs-brand'>{brand}</span>" if brand else "",
        nav=nav,
        shell_class="crs-shell" + ("" if toc else " no-toc"),
        crumbs=f"<div class='crs-crumbs'>{crumbs}</div>" if crumbs else "",
        h1=title,
        subtitle=f"<p class='crs-sub'>{subtitle}</p>" if subtitle else "",
        meta=f"<div class='crs-meta'>{chips}</div>" if chips else "",
        body=body,
        stamp=stamp,
        toc="<nav class='crs-toc' data-auto aria-label='On this page'></nav>" if toc else "",
        js=theme.static("pages.js"),
    )
    return _template("page.html").substitute(values)


def redirect(target: str, title: str = "This page", note: str = "") -> str:
    """Meta-refresh stub left at an old URL (marked, so a writer can tell a stub from a real page)."""
    return _template("redirect.html").substitute(
        target=esc(target), title=esc(title), note=f" ({esc(note)})" if note else ""
    )


def _strip(text: str) -> str:
    import re

    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text)).strip()
