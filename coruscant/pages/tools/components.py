"""HTML building blocks of a results page. Every function returns an HTML string; text arguments are HTML (escape
user text with :func:`esc`), so captions and labels may carry markup and LaTeX ($...$, typeset by MathJax).

Results first: :func:`lede`, :func:`metrics` (each metric defined once, in LaTeX), :func:`stats` (key numbers),
:func:`figure`; then variants behind :func:`tabs`; details in :func:`details` folds; :func:`caveats` last.
"""

from __future__ import annotations

import html as _html
import numbers
import os
import re
from pathlib import Path

MISSING = "&ndash;"


def esc(text) -> str:
    """Escape text for HTML (quotes included)."""
    return _html.escape(str(text), quote=True)


def slug(text: str) -> str:
    """Anchor id from a heading: lower case, markup and LaTeX dropped, words joined by '-'."""
    t = _html.unescape(re.sub(r"<[^>]+>|\$[^$]*\$", "", str(text))).lower()
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-") or "s"


def attrs(**kw) -> str:
    """HTML attributes; ``class_`` -> class, ``data_x`` -> data-x, None / False skipped, True -> bare attribute."""
    out = []
    for k, v in kw.items():
        if v is None or v is False:
            continue
        name = k.rstrip("_").replace("_", "-")
        out.append(f" {name}" if v is True else f' {name}="{esc(v)}"')
    return "".join(out)


def relsrc(target: str | os.PathLike, page: str | os.PathLike) -> str:
    """Path of ``target`` as seen from the page file ``page`` (both absolute or both relative to one root)."""
    return os.path.relpath(Path(target).resolve(), Path(page).resolve().parent)


# ------------------------------------------------------------------------------------------------- numbers


def fmt(value, digits: int = 4, missing: str = MISSING) -> str:
    """One number for a page: integers with thousands separators, floats to ``digits`` decimals, NaN / None missing."""
    if value is None or _isnan(value):
        return missing
    if _is_bool(value):
        return str(bool(value))
    if _is_int(value):
        return f"{int(value):,}"
    if _is_float(value):
        v = float(value)
        return f"{v:,.{digits}f}" if abs(v) >= 1e4 else f"{v:.{digits}f}"
    return str(value)


def _is_bool(v) -> bool:
    return type(v).__name__ in {"bool", "bool_"}


def _is_int(v) -> bool:
    return isinstance(v, numbers.Integral) and not _is_bool(v)


def _is_float(v) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, numbers.Integral) and not _is_bool(v)


def asym(value: float, minus: float, plus: float, digits: int = 3) -> str:
    """Value with asymmetric errors in LaTeX: $0.805^{+0.020}_{-0.018}$ (mode with 34 % each side)."""
    return f"${value:.{digits}f}^{{+{plus:.{digits}f}}}_{{-{minus:.{digits}f}}}$"


def pm(value: float, err: float, digits: int = 3) -> str:
    """Value with a symmetric error in LaTeX: $0.805 \\pm 0.019$."""
    return f"${value:.{digits}f} \\pm {err:.{digits}f}$"


# ----------------------------------------------------------------------------------------------- structure


def section(title: str, body: str = "", *, id: str | None = None, level: int = 2) -> str:
    """Heading with an anchor (listed in the page's table of contents when level 2), then the body."""
    return f"<h{level} id='{esc(id or slug(title))}'>{title}</h{level}>{body}"


def lede(text: str) -> str:
    """The plain-language opening paragraph: what is measured, on which data, which version."""
    return f"<p class='lead'>{text}</p>"


def callout(body: str, kind: str = "note", title: str = "") -> str:
    """Boxed remark; ``kind``: note (grey), info (blue), ok (green), caution (orange), warn (magenta)."""
    if kind not in {"note", "info", "ok", "caution", "warn"}:
        raise ValueError(f"callout kind {kind!r}")
    head = f"<div class='ttl'>{title}</div>" if title else ""
    return f"<div class='crs-callout {kind}'>{head}{body}</div>"


def metrics(items, title: str = "") -> str:
    """The metric box near the top: each symbol defined once. ``items``: (symbol, definition[, words]); symbol and
    definition in LaTeX with their $ delimiters."""
    rows = []
    for it in items:
        sym, definition, *words = it
        extra = f"<span class='w'>{words[0]}</span>" if words and words[0] else ""
        rows.append(f"<dt>{sym}</dt><dd>{definition}{extra}</dd>")
    head = f"<div class='ttl'>{title}</div>" if title else ""
    return f"<div class='crs-metrics'>{head}<dl>{''.join(rows)}</dl></div>"


def stats(items, cols: int | None = None) -> str:
    """Key numbers as tiles. ``items``: (label, value[, sub[, colour index]]) or dicts with those keys; value is HTML
    (format numbers with :func:`fmt`)."""
    tiles = []
    for i, it in enumerate(items):
        d = it if isinstance(it, dict) else dict(zip(("label", "value", "sub", "c"), it))
        c = d.get("c", i)
        sub = f"<div class='s'>{d['sub']}</div>" if d.get("sub") else ""
        style = f" style='--c:var(--crs-c{int(c) % 8})'" if c is not None else ""
        tiles.append(
            f"<div class='crs-stat'{style}><div class='v'>{d['value']}</div>"
            f"<div class='l'>{d['label']}</div>{sub}</div>"
        )
    style = f" style='grid-template-columns:repeat({cols},minmax(0,1fr))'" if cols else ""
    return f"<div class='crs-stats'{style}>{''.join(tiles)}</div>"


def figure(
    src: str,
    caption: str = "",
    *,
    alt: str = "",
    id: str | None = None,
    width: str | None = None,
    lazy: bool = True,
    numbered: bool = True,
) -> str:
    """A figure where its script wrote it (``src`` relative to the page, see :func:`relsrc`); click to zoom.
    ``numbered``: 'Figure n.' before the caption. ``width``: CSS width of the image (e.g. '70%')."""
    style = f" style='width:{esc(width)}'" if width else ""
    img = (
        f'<img src="{esc(src)}" alt="{esc(alt or Path(src).stem)}"' + (' loading="lazy"' if lazy else "") + f"{style}>"
    )
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    cls = "crs-fig" if numbered else "crs-fig nonum"
    return f"<figure class='{cls}'{attrs(id=id)}>{img}{cap}</figure>"


def grid(*items: str, cols: int = 2, min_width: str | None = None) -> str:
    """Side-by-side blocks (figures, tables); one column on narrow screens. ``min_width``: auto-fill columns instead."""
    if min_width:
        style = f"grid-template-columns:repeat(auto-fill,minmax({min_width},1fr))"
    else:
        style = f"grid-template-columns:repeat({cols},minmax(0,1fr))"
    return f"<div class='crs-grid' style='{style}'>{''.join(items)}</div>"


def details(summary: str, body: str, *, open: bool = False, id: str | None = None) -> str:
    """Fold, closed by default (method, equations, per-variant tables, provenance); a link to an id inside opens it."""
    return f"<details{attrs(id=id, open=open)}><summary>{summary}</summary><div class='in'>{body}</div></details>"


def tabs(group: str, panes, *, label: str = "", default: str | None = None) -> str:
    """Buttons showing one pane at a time. ``panes``: (title, html) or (key, title, html); the first (or ``default``)
    pane is shown, so put the fiducial first. Every block of the same ``group`` on a page switches together, and the
    choice is kept in the URL (?group=key). Without JavaScript every pane is shown."""
    norm = [(slug(p[0]), p[0], p[1]) if len(p) == 2 else tuple(p) for p in panes]
    keys = [k for k, _, _ in norm]
    if not norm or len(set(keys)) != len(keys):
        raise ValueError(f"tabs {group}: empty or repeated keys {keys}")
    if default is not None and default not in keys:
        raise ValueError(f"tabs {group}: default {default!r} not in {keys}")
    body = "".join(f"<div class='tabpane'{attrs(data_tab=k, data_title=t)}>{h}</div>" for k, t, h in norm)
    return f"<div class='tabs'{attrs(data_group=group, data_label=label or None, data_default=default)}>{body}</div>"


def cards(items, min_width: str = "270px") -> str:
    """Hub cards. ``items``: dicts with title, href, text and optionally img (thumbnail src), tag (badge text), c
    (colour index); or (title, href, text) tuples."""
    out = []
    for i, it in enumerate(items):
        d = it if isinstance(it, dict) else dict(zip(("title", "href", "text"), it))
        c = d.get("c", i)
        img = f"<img src='{esc(d['img'])}' alt='' loading='lazy'>" if d.get("img") else ""
        tag = f" {badge(d['tag'])}" if d.get("tag") else ""
        out.append(
            f"<a class='card' href='{esc(d['href'])}' style='--c:var(--crs-c{int(c) % 8})'>{img}"
            f"<h3>{d['title']}{tag}</h3><p>{d.get('text', '')}</p></a>"
        )
    grid = f"grid-template-columns:repeat(auto-fill,minmax({min_width},1fr))"
    return f"<div class='cards' style='{grid}'>{''.join(out)}</div>"


def badge(text: str, kind: str = "") -> str:
    """Small label, kind '' (grey), info, ok, caution or warn; e.g. badge('preliminary', 'caution')."""
    return f"<span class='crs-badge {kind}'>{text}</span>"


def eq(tex: str, tag: str | None = None) -> str:
    """Displayed equation (TeX without delimiters); ``tag`` numbers it."""
    t = f"\\tag{{{tag}}}" if tag else ""
    return f"<div class='crs-eq'>$${tex}{t}$$</div>"


def caveats(items, title: str = "Caveats") -> str:
    """The one caveat list of a page (one line each, preliminary items included), at the end."""
    lis = "".join(f"<li>{c}</li>" for c in items)
    return f"<section class='crs-caveats'>{section(title)}<ul>{lis}</ul></section>"


def link(href: str, text: str, **kw) -> str:
    return f"<a href='{esc(href)}'{attrs(**kw)}>{text}</a>"


def navbar(items, current: str | None = None) -> str:
    """Links for the page's top bar; ``items``: (href, label); the one equal to ``current`` (href or label) is on."""
    out = []
    for href, label in items:
        here = " class='here' aria-current='page'" if current in (href, label) else ""
        out.append(f"<a href='{esc(href)}'{here}>{label}</a>")
    return "<nav class='crs-nav'>" + "".join(out) + "</nav>"


def code(text: str, lang: str | None = None) -> str:
    """Code block, highlighted by pygments when installed (inline styles, so it works in self-contained pages)."""
    if lang:
        try:
            from pygments import highlight
            from pygments.formatters import HtmlFormatter
            from pygments.lexers import get_lexer_by_name

            body = highlight(
                text, get_lexer_by_name(lang), HtmlFormatter(nowrap=True, noclasses=True, style="friendly")
            )
            return f"<pre class='nomath'><code>{body}</code></pre>"
        except Exception:  # unknown lexer or no pygments: plain block
            pass
    return f"<pre class='nomath'><code>{esc(text)}</code></pre>"


def stamp(generator: str = "", sources=(), version: str = "", when: str | None = None, git: str = "") -> str:
    """Provenance line for the footer: date, the script that wrote the page, the tables it read, data version, git."""
    import datetime

    when = when or datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"Generated {esc(when)}"]
    if generator:
        parts[0] += f" by <code>{esc(generator)}</code>"
    if sources:
        parts.append("from " + ", ".join(f"<code>{esc(s)}</code>" for s in sources))
    if version:
        parts.append(f"data {esc(version)}")
    if git:
        parts.append(f"git {esc(git)}")
    return " &middot; ".join(parts)


# -------------------------------------------------------------------------------------------------- tables


def table(
    data,
    *,
    digits=4,
    columns=None,
    header=None,
    raw: bool = False,
    sortable: bool = False,
    caption: str = "",
    missing: str = MISSING,
    index: bool = False,
    cls: str = "t",
) -> str:
    """HTML table from a pandas DataFrame, a list of dicts, or a list of rows with ``header``. Numbers through
    :func:`fmt` (``digits``: int, or {column: int}); ``raw``: cells and headers are HTML already (else escaped);
    ``sortable``: click a header to sort (numbers sort as numbers). Wide tables scroll sideways."""
    head, rows = _rows(data, columns, header, index)
    dig = digits if isinstance(digits, dict) else {}
    d0 = 4 if isinstance(digits, dict) else digits
    show = (lambda v: str(v)) if raw else esc

    def td(col, v):
        num = _is_int(v) or _is_float(v)
        txt = fmt(v, dig.get(col, d0), missing) if (num or v is None or _isnan(v)) else show(v)
        sort = f" data-v='{float(v)!r}'" if num and not _isnan(v) else ""
        return f"<td{sort}>{txt}</td>"

    thead = "".join(f"<th>{show(h)}</th>" for h in head)
    tbody = "".join("<tr>" + "".join(td(h, v) for h, v in zip(head, r)) + "</tr>" for r in rows)
    cap = f"<caption>{caption}</caption>" if caption else ""
    klass = cls + (" sortable" if sortable else "")
    inner = f"{cap}<thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody>"
    return f"<div class='crs-scroll'><table class='{klass}'>{inner}</table></div>"


def _isnan(v) -> bool:
    """NaN, pandas.NA or None-like (anything not equal to itself)."""
    try:
        return bool(v != v)  # noqa: PLR0124
    except (TypeError, ValueError):
        return True  # pandas.NA: its comparison is ambiguous


def _rows(data, columns, header, index):
    if hasattr(data, "columns") and hasattr(data, "itertuples"):  # DataFrame
        df = data.reset_index() if index else data
        cols = list(columns or df.columns)
        names = [" ".join(map(str, c)).strip() if isinstance(c, tuple) else c for c in cols]
        return names, [list(r) for r in df[cols].itertuples(index=False, name=None)]
    data = list(data)
    if data and isinstance(data[0], dict):
        cols = list(columns or data[0].keys())
        return cols, [[d.get(c) for c in cols] for d in data]
    if header is None:
        raise ValueError("table: rows need a header")
    return list(header), [list(r) for r in data]


def kv(pairs, raw: bool = True) -> str:
    """Two-column key / value table (provenance, settings)."""
    rows = "".join(f"<tr><td>{k if raw else esc(k)}</td><td>{v if raw else esc(v)}</td></tr>" for k, v in pairs)
    return f"<div class='crs-scroll'><table class='t w kv'><tbody>{rows}</tbody></table></div>"


def git_head(repo) -> str:
    """Short HEAD hash of a git repository, for the stamp ('?' when unavailable)."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or "?"
    except Exception:
        return "?"
