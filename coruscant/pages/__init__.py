"""coruscant.pages: one look and one set of tools for HTML results pages.

    from coruscant import pages as cp

    site = cp.Site(root="pages", stop=Path("/workspace").parent, page_defaults=dict(brand="My pages"))
    body = (cp.lede("What is measured, on which data.")
            + cp.metrics([(r"$\\sigma$", r"$1.4826\\,\\mathrm{median}|x - \\mathrm{median}\\,x|$", "NMAD")])
            + cp.stats([("NMAD", cp.fmt(0.0137)), ("objects", cp.fmt(12345))])
            + cp.figure(site.src("/abs/fig.png", "sec/page.html"), "Caption with the detail.")
            + cp.tabs("sample", [("fiducial", "..."), ("variant", "...")])
            + cp.caveats(["One line each."]))
    site.publish("sec/page.html", site.page("sec/page.html", "Title", body, stamp=cp.stamp(__file__, ["t.csv"])))

Layout: tools/ (Python), templates/ (HTML skeletons), static/ (pages.css, pages.js). Pages inline the stylesheet and
script, link the web fonts installed once per site (or embed them: fonts="embed"), and load MathJax (and Plotly when
asked) from jsdelivr. Owner-only pages: make_private_dir() + write_private() (self-contained, mode 0600).
Stdlib only at import (numpy, fontTools, mistune, pygments are imported by the functions that need them).
"""

# flake8: noqa: F401  (re-exports: the public API)
from .tools import theme
from .tools.components import (
    asym,
    attrs,
    badge,
    callout,
    cards,
    caveats,
    code,
    details,
    eq,
    esc,
    figure,
    fmt,
    git_head,
    grid,
    kv,
    lede,
    link,
    metrics,
    navbar,
    pm,
    relsrc,
    section,
    slug,
    stamp,
    stats,
    table,
    tabs,
)
from .tools.diagrams import flow
from .tools.layout import page, redirect
from .tools.links import LinkReport, check_links
from .tools.mdtext import markdown, protect_math
from .tools.publish import Site, embed_images, local_refs, make_private_dir, owner_only, write_private, write_text
from .tools.theme import CYCLE, SANS, SERIF, font_css_embedded, install_fonts, mathjax, plotly

__all__ = [n for n in dir() if not n.startswith("_")]  # noqa: F405
