"""The look shared by pages and figures: palette and sizes read from the matplotlib style (one source), the bundled
Computer Modern web fonts, and the pinned JavaScript frameworks (MathJax for LaTeX, Plotly for interactive plots).

Stdlib only at import; fontTools (a matplotlib dependency) is imported when fonts are built, brotli when available
(WOFF2, else WOFF).
"""

from __future__ import annotations

import base64
import functools
import hashlib
import io
import json
import os
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]  # coruscant/pages
PLOTS = PACKAGE.parent / "plots"
STYLE_FILE = PLOTS / "styles" / "light.mplstyle"
FONT_DIR = PLOTS / "fonts"
STATIC = PACKAGE / "static"
TEMPLATES = PACKAGE / "templates"

FAMILY = "Coruscant CM Serif"  # the renamed CMU Serif of coruscant.plots (OFL: modified fonts carry a new name)
SERIF = f"'{FAMILY}','CMU Serif','Latin Modern Roman','Computer Modern Serif',STIXGeneral,'DejaVu Serif',Georgia,serif"
SANS = "system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace"
FONTS = {"serif": SERIF, "sans": SANS}

#: (weight, style) -> bundled TrueType file
FONT_FILES = {
    (400, "normal"): "coruscant-cm-serif-regular.ttf",
    (400, "italic"): "coruscant-cm-serif-italic.ttf",
    (700, "normal"): "coruscant-cm-serif-bold.ttf",
    (700, "italic"): "coruscant-cm-serif-bold-italic.ttf",
}
#: code points kept in the web subsets: Latin, Greek, punctuation, super/subscripts, letterlike, arrows, maths, shapes
UNICODE_RANGES = (
    (0x20, 0x7E),
    (0xA0, 0x17F),
    (0x370, 0x3FF),
    (0x2000, 0x206F),
    (0x2070, 0x209F),
    (0x20AC, 0x20AC),
    (0x2100, 0x214F),
    (0x2190, 0x21FF),
    (0x2200, 0x22FF),
    (0x2300, 0x23FF),
    (0x25A0, 0x25FF),
    (0xFB00, 0xFB06),
)
_SUBSET_VERSION = "2"  # bump when the subsetting options change (part of the font file names)

CDN = "https://cdn.jsdelivr.net/npm"
MATHJAX_VERSION = "3.2.2"
PLOTLY_VERSION = "2.35.2"


# ------------------------------------------------------------------------------------------- palette and sizes


@functools.lru_cache(maxsize=None)
def mplstyle(path: str | os.PathLike = STYLE_FILE) -> dict[str, str]:
    """Key -> raw value of a matplotlib style file (comments stripped)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip()
    return out


def palette(path: str | os.PathLike = STYLE_FILE) -> tuple[str, ...]:
    """The colour cycle of the style, as '#rrggbb' strings (the colours of every coruscant figure)."""
    cycle = mplstyle(path)["axes.prop_cycle"]
    return tuple("#" + c.lower() for c in re.findall(r"'([0-9a-fA-F]{6})'", cycle))


def sizes(path: str | os.PathLike = STYLE_FILE) -> dict[str, float]:
    """Font sizes and axis geometry of the style, for interactive plots that should match the figures."""
    s = mplstyle(path)
    keys = ("font.size", "axes.labelsize", "xtick.labelsize", "legend.fontsize", "axes.linewidth", "xtick.major.size")
    out = {k: float(s[k]) for k in keys}
    out["grid.color"] = "#" + s["grid.color"].lower()
    return out


CYCLE = palette()


# ------------------------------------------------------------------------------------------------------ fonts


@functools.lru_cache(maxsize=None)
def _ttf_digest(name: str) -> str:
    return hashlib.sha256((FONT_DIR / name).read_bytes()).hexdigest()


def font_flavor() -> str:
    """'woff2' when brotli is importable, else 'woff' (zlib, always available)."""
    try:
        import brotli  # noqa: F401
    except ImportError:
        return "woff"
    return "woff2"


def font_name(key: tuple[int, str], flavor: str) -> str:
    """File name of a web subset: the TTF stem plus a hash of the TTF, the subset ranges and the flavour, so a new font
    or new options never reuse a cached file."""
    ttf = FONT_FILES[key]
    tag = hashlib.sha256(f"{_ttf_digest(ttf)}|{UNICODE_RANGES}|{flavor}|{_SUBSET_VERSION}".encode()).hexdigest()[:10]
    return f"{Path(ttf).stem}-{tag}.{flavor}"


@functools.lru_cache(maxsize=None)
def font_bytes(key: tuple[int, str], flavor: str) -> bytes:
    """Web subset of one bundled font (fontTools subsetter, layout features and names kept)."""
    from fontTools import subset

    opts = subset.Options()
    opts.flavor = flavor
    opts.layout_features = ["*"]
    opts.name_IDs = ["*"]
    opts.name_languages = ["*"]
    opts.notdef_outline = True
    opts.drop_tables += ["FFTM"]  # FontForge timestamp: not needed, and the subsetter warns about it
    font = subset.load_font(str(FONT_DIR / FONT_FILES[key]), opts)
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=[u for lo, hi in UNICODE_RANGES for u in range(lo, hi + 1)])
    sub.subset(font)
    buf = io.BytesIO()
    subset.save_font(font, buf, opts)
    return buf.getvalue()


def install_fonts(dest: str | os.PathLike, *, mode: int = 0o640, flavor: str | None = None) -> dict:
    """Write the four web subsets (and the OFL licence) into ``dest`` unless present; returns {(weight, style): path}.
    Idempotent and cheap once installed (existence checks only)."""
    dest = Path(dest)
    flavor = flavor or font_flavor()
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for key in FONT_FILES:
        path = dest / font_name(key, flavor)
        if not path.exists():
            _write_bytes(path, font_bytes(key, flavor), mode)
        out[key] = path
    for name in ("OFL.txt", "FONTLOG.md"):
        if not (dest / name).exists() or (dest / name).read_bytes() != (FONT_DIR / name).read_bytes():
            _write_bytes(dest / name, (FONT_DIR / name).read_bytes(), mode)
    return out


def _write_bytes(path: Path, data: bytes, mode: int) -> None:
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        os.write(fd, data)
        os.fchmod(fd, mode)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _face(key: tuple[int, str], src: str, flavor: str) -> str:
    weight, style = key
    return (
        f"@font-face{{font-family:'{FAMILY}';font-weight:{weight};font-style:{style};font-display:swap;"
        f"src:{src} format('{flavor}')}}"
    )


def font_css_links(href_dir: str, files: dict) -> str:
    """@font-face rules pointing at installed subsets (``files`` from :func:`install_fonts`), ``href_dir`` relative to
    the page."""
    href_dir = href_dir.rstrip("/")
    return "\n".join(_face(k, f"url('{href_dir}/{Path(p).name}')", Path(p).suffix[1:]) for k, p in files.items())


def font_css_embedded(flavor: str | None = None) -> str:
    """@font-face rules with the subsets inlined as base64 (self-contained pages; about 0.5 MB in all)."""
    flavor = flavor or font_flavor()
    mime = f"font/{flavor}"
    return "\n".join(
        _face(k, f"url(data:{mime};base64,{base64.b64encode(font_bytes(k, flavor)).decode()})", flavor)
        for k in FONT_FILES
    )


# ------------------------------------------------------------------------------------------------- frameworks


def mathjax(macros: dict[str, str | list] | None = None) -> str:
    """MathJax 3 (CHTML, pinned, jsdelivr) for LaTeX: $...$ and \\(...\\) inline, $$...$$ and \\[...\\] displayed;
    ``macros``: {"Msun": r"M_\\odot", "deg": ["^{#1}", 1]} for \\Msun, \\deg{x}. Elements with class ``nomath`` are
    skipped."""
    cfg = {
        "tex": {
            "inlineMath": [["$", "$"], ["\\(", "\\)"]],
            "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
            "processEscapes": True,
            "macros": macros or {},
        },
        "options": {"ignoreHtmlClass": "nomath"},
        "chtml": {"scale": 1.0, "matchFontHeight": False},
    }
    return (
        f"<script>window.MathJax={json.dumps(cfg)};</script>"
        f"<script async src='{CDN}/mathjax@{MATHJAX_VERSION}/es5/tex-mml-chtml.js'></script>"
    )


def plotly() -> str:
    """Plotly.js (pinned, jsdelivr), once per page that has interactive plots."""
    return f"<script src='{CDN}/plotly.js-dist-min@{PLOTLY_VERSION}/plotly.min.js'></script>"


def css_vars(font: str = "serif") -> str:
    """CSS custom properties of the theme: palette (--crs-c0 ... --crs-c7) and the body font."""
    if font not in FONTS:
        raise ValueError(f"font must be one of {sorted(FONTS)}, not {font!r}")
    cols = ";".join(f"--crs-c{i}:{c}" for i, c in enumerate(CYCLE))
    return f":root{{{cols};--crs-font:{FONTS[font]};--crs-mono:{MONO}}}"


def static(name: str) -> str:
    """Text of a file of coruscant/pages/static (pages.css, pages.js)."""
    return (STATIC / name).read_text()
