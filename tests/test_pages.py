"""coruscant.pages: page shell, components, fonts, publishing rules (missing / owner-only resources, private pages),
link check, explorers (Python twins of the JavaScript) and markdown with LaTeX. Hermetic: everything under tmp_path."""

from __future__ import annotations

import json
import os
import re
import stat
from html.parser import HTMLParser

import numpy as np
import pytest

import coruscant.pages as cp
from coruscant.pages.tools import explorers as ex
from coruscant.pages.tools import theme

VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "source",
    "track",
    "wbr",
    "path",
    "rect",
    "stop",
    "circle",
    "line",
}


class _Balance(HTMLParser):
    """Every non-void element closed in order (scripts and styles are opaque to the parser)."""

    def __init__(self):
        super().__init__()
        self.stack, self.errors = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"</{tag}> with open {self.stack[-3:]}")
            if tag in self.stack:
                while self.stack and self.stack.pop() != tag:
                    pass
        else:
            self.stack.pop()


def balanced(html: str) -> list[str]:
    p = _Balance()
    p.feed(html)
    p.close()
    return p.errors + ([f"unclosed {p.stack}"] if p.stack else [])


# ------------------------------------------------------------------------------------------------------ theme


def test_palette_and_sizes_are_those_of_the_matplotlib_style():
    import matplotlib

    from coruscant.plots import plot as plot_module

    plot_module.plot_settings()
    mpl = tuple(matplotlib.colors.to_hex(c["color"]) for c in matplotlib.rcParams["axes.prop_cycle"])
    assert cp.CYCLE == mpl and len(cp.CYCLE) == 8
    s = theme.sizes()
    assert s["font.size"] == matplotlib.rcParams["font.size"]
    assert s["axes.labelsize"] == float(matplotlib.rcParams["axes.labelsize"])
    assert theme.FAMILY in matplotlib.rcParams["font.serif"]


def test_css_vars_carry_the_palette_and_reject_unknown_fonts():
    css = theme.css_vars("serif")
    assert all(f"--crs-c{i}:{c}" in css for i, c in enumerate(cp.CYCLE)) and theme.FAMILY in css
    assert "system-ui" in theme.css_vars("sans")
    with pytest.raises(ValueError):
        theme.css_vars("comic")


def test_mathjax_config_and_pinned_frameworks():
    mj = cp.mathjax({"Msun": r"M_\odot"})
    cfg = json.loads(re.search(r"window.MathJax=(\{.*?\});</script>", mj).group(1))
    assert cfg["tex"]["inlineMath"][0] == ["$", "$"] and cfg["tex"]["macros"] == {"Msun": r"M_\odot"}
    assert f"mathjax@{theme.MATHJAX_VERSION}" in mj and f"plotly.js-dist-min@{theme.PLOTLY_VERSION}" in cp.plotly()


# ------------------------------------------------------------------------------------------------------ fonts


def test_install_fonts_writes_named_subsets_with_glyphs_and_licence(tmp_path):
    from fontTools.ttLib import TTFont

    files = cp.install_fonts(tmp_path / "fonts")
    assert set(files) == set(theme.FONT_FILES) and (tmp_path / "fonts" / "OFL.txt").exists()
    reg = files[(400, "normal")]
    assert reg.suffix == "." + theme.font_flavor() and stat.S_IMODE(reg.stat().st_mode) == 0o640
    font = TTFont(str(reg))
    cmap = font.getBestCmap()
    assert all(ord(ch) in cmap for ch in "Az09<>_|{}αβσΔ±×–") and font["name"].getDebugName(1) == theme.FAMILY
    assert reg.stat().st_size < (theme.FONT_DIR / theme.FONT_FILES[(400, "normal")]).stat().st_size / 2
    mtime = reg.stat().st_mtime_ns
    assert cp.install_fonts(tmp_path / "fonts") == files and reg.stat().st_mtime_ns == mtime  # idempotent


def test_font_name_changes_with_flavour():
    k = (400, "normal")
    assert theme.font_name(k, "woff") != theme.font_name(k, "woff2")


def test_embedded_font_css_is_self_contained():
    css = cp.font_css_embedded("woff")
    assert css.count("@font-face") == 4 and css.count("url(data:font/woff;base64,") == 4
    assert not cp.local_refs(f"<style>{css}</style>")


# ------------------------------------------------------------------------------------------------- components


def test_fmt_numbers():
    assert cp.fmt(12345) == "12,345" and cp.fmt(np.int64(7)) == "7" and cp.fmt(0.123456, 3) == "0.123"
    assert cp.fmt(float("nan")) == cp.fmt(None) == "&ndash;" and cp.fmt(np.float32(2.5), 1) == "2.5"
    assert cp.fmt(np.bool_(True)) == "True" and cp.fmt("x<y") == "x<y" and cp.fmt(123456.7, 1) == "123,456.7"
    assert cp.asym(0.805, 0.018, 0.02) == "$0.805^{+0.020}_{-0.018}$" and cp.pm(1, 0.5, 1) == r"$1.0 \pm 0.5$"


def test_table_from_dataframe_dicts_and_rows():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"name": ["a<b", "c"], "n": [1200, 3], "x": [0.5, np.nan]})
    h = cp.table(df, digits={"x": 2}, sortable=True, caption="cap")
    assert "a&lt;b" in h and "1,200" in h and "0.50" in h and "&ndash;" in h and "class='t sortable'" in h
    assert "data-v='1200.0'" in h and "<caption>cap</caption>" in h and not balanced(h)
    assert cp.table([{"a": 1, "b": "<i>x</i>"}], raw=True).count("<i>x</i>") == 1
    assert "<th>u</th>" in cp.table([[1, 2]], header=["u", "v"])
    with pytest.raises(ValueError):
        cp.table([[1, 2]])


def test_tabs_markup_and_errors():
    h = cp.tabs("sample", [("fiducial", "<p>a</p>"), ("wide cut", "<p>b</p>")], label="sample", default="wide-cut")
    assert h.count("class='tabpane'") == 2 and 'data-group="sample"' in h and 'data-default="wide-cut"' in h
    assert 'data-tab="fiducial"' in h and not balanced(h)
    with pytest.raises(ValueError, match="repeated"):
        cp.tabs("g", [("a", "1"), ("a", "2")])
    with pytest.raises(ValueError, match="default"):
        cp.tabs("g", [("a", "1")], default="b")


def test_blocks_are_balanced_and_carry_their_classes():
    blocks = [
        cp.callout("x", "warn", title="t"),
        cp.metrics([(r"$\eta$", r"$N(|\delta z|>0.15)/N$", "outlier fraction")], title="Metrics"),
        cp.stats([("NMAD", "0.0137", "N = 1"), {"label": "η", "value": "1 %", "c": 3}]),
        cp.figure("f.png", "caption $x$", id="fig1"),
        cp.grid("<p>a</p>", "<p>b</p>", cols=2),
        cp.details("Method", "<p>m</p>", id="m"),
        cp.cards([("A", "a.html", "text"), {"title": "B", "href": "b.html", "img": "t.png", "tag": "new"}]),
        cp.caveats(["one", "two"]),
        cp.section("Results &amp; more", "<p>x</p>"),
        cp.code("x = 1 < 2", "python"),
        cp.kv([("file", "<code>t.csv</code>")]),
        cp.navbar([("a.html", "A"), ("b.html", "B")], current="B"),
        cp.flow([("Linear", "55 → 512"), {"label": "Loss", "dashed": True, "detail": "$\\mathcal{L}$"}]),
    ]
    for b in blocks:
        assert not balanced(b), b
    with pytest.raises(ValueError):
        cp.callout("x", "red")
    assert "class='crs-callout warn'" in blocks[0] and "id='results-more'" in blocks[8]
    assert "aria-current" in blocks[11] and "dash" in blocks[12] and "crs-flow-d" in blocks[12]


def test_slug():
    assert cp.slug("Key <b>results</b> $\\sigma$ (v6.2)") == "key-results-v6-2" and cp.slug("$$") == "s"


# ------------------------------------------------------------------------------------------------------ pages


def test_page_shell():
    body = cp.lede(r"Scope with $\sigma_{\rm NMAD}$ and $$x^2$$.") + cp.section("Results") + cp.section("Caveats")
    h = cp.page("NMAD of <i>v6</i>", body, subtitle="sub", meta=[("data", "v6.2")], stamp=cp.stamp("gen.py", ["t.csv"]))
    assert h.startswith("<!doctype html>") and "<title>NMAD of v6</title>" in h and "<h1>NMAD of <i>v6</i></h1>" in h
    assert r"$\sigma_{\rm NMAD}$" in h and "$$x^2$$" in h and h.count("tex-mml-chtml.js") == 1 and "plotly" not in h
    assert "data <b>v6.2</b>" in h and "<code>gen.py</code>" in h and "<code>t.csv</code>" in h
    assert not balanced(h), balanced(h)
    h2 = cp.page("t", "", mathjax=False, plotly=True, toc=False, font="sans", fonts="embed")
    assert "window.MathJax=" not in h2 and h2.count("plotly.min.js") == 1 and "no-toc" in h2
    assert "<nav class='crs-toc'" not in h2 and "<nav class='crs-toc'" in h
    assert "url(data:font/" in h2 and not cp.local_refs(h2)


def test_redirect_stub():
    h = cp.redirect("../new/page.html", "Old page")
    assert "url=../new/page.html" in h and "<!-- coruscant.pages redirect -->" in h


# ------------------------------------------------------------------------------------------------- publishing


def _tree(tmp_path):
    """root/ (pages, 2750) + figs/{public (0640), private (0600), in an owner-only dir}."""
    root, figs = tmp_path / "site", tmp_path / "figs"
    for d in (root, figs, figs / "closed"):
        d.mkdir()
    os.chmod(root, 0o2750)
    os.chmod(figs, 0o2750)
    os.chmod(figs / "closed", 0o700)
    for p, mode in ((figs / "pub.png", 0o640), (figs / "own.png", 0o600), (figs / "closed" / "in.png", 0o640)):
        p.write_bytes(b"\x89PNG\r\n")
        os.chmod(p, mode)
    return cp.Site(root=root, stop=tmp_path), figs


def test_site_publish_writes_group_readable_page_with_fonts_and_cache_busting(tmp_path):
    site, figs = _tree(tmp_path)
    rel = "sec/page.html"
    html = site.page(rel, "T", cp.figure(site.src(figs / "pub.png", rel), "c"))
    out = site.publish(rel, html)
    assert stat.S_IMODE(out.stat().st_mode) == 0o640
    text = out.read_text()
    assert re.search(r'src="\.\./\.\./figs/pub\.png\?v=\d+"', text)
    fonts = re.findall(r"url\('([^']+)'\)", text)
    assert len(fonts) == 4 and all((out.parent / f).exists() for f in fonts)
    assert cp.check_links(site.root, stop=tmp_path).ok


def test_site_publish_refuses_missing_and_owner_only_resources(tmp_path):
    site, figs = _tree(tmp_path)
    rel = "p.html"
    with pytest.raises(FileNotFoundError, match="missing"):
        site.publish(rel, cp.figure("nothere.png"))
    with pytest.raises(PermissionError, match="owner-only"):
        site.publish(rel, cp.figure(site.src(figs / "own.png", rel)))
    with pytest.raises(PermissionError, match="owner-only"):
        site.publish(rel, cp.figure(site.src(figs / "closed" / "in.png", rel)))
    with pytest.raises(FileNotFoundError):  # stylesheets and scripts count too
        site.publish(rel, "<link rel='stylesheet' href='x.css'>")
    assert not (site.root / rel).exists()


def test_site_resolves_aliased_roots_and_defaults_stop_to_the_shared_directory(tmp_path):
    site, figs = _tree(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    rel = "p.html"
    via_alias = cp.Site(root=alias / "site", stop=alias)  # projectdirs vs cdirs: same tree, two spellings
    via_alias.publish(rel, cp.figure(os.path.relpath(figs / "pub.png", site.root)))
    with pytest.raises(PermissionError):
        via_alias.publish(rel, cp.figure(os.path.relpath(figs / "own.png", site.root)))
    default = cp.Site(root=site.root)  # no stop: tmp_path (0700) is shared by page and figure, so not checked
    default.publish(rel, cp.figure(os.path.relpath(figs / "pub.png", site.root)))
    with pytest.raises(PermissionError):
        default.publish(rel, cp.figure(os.path.relpath(figs / "closed" / "in.png", site.root)))


def test_browser_check_keeps_screenshots_of_private_pages_private(tmp_path):
    from coruscant.pages.tools import browser

    d = cp.make_private_dir(tmp_path / "private")
    page = cp.write_private(d / "p.html", cp.page("P", "", fonts="embed"))
    shared = tmp_path / "shots"
    shared.mkdir(mode=0o750)
    os.chmod(shared, 0o2750)
    with pytest.raises(PermissionError, match="owner-only directory"):
        browser.check(page, shared / "p")


def test_redirect_never_overwrites_a_page(tmp_path):
    site, _ = _tree(tmp_path)
    site.publish("new.html", cp.page("n", ""))
    site.redirect("old.html", "new.html", "Old")
    site.redirect("old.html", "new.html", "Old")  # a stub may be rewritten
    with pytest.raises(FileExistsError):
        site.redirect("new.html", "old.html")


def test_write_private_is_owner_only_and_self_contained(tmp_path):
    site, figs = _tree(tmp_path)
    d = cp.make_private_dir(tmp_path / "private")
    assert stat.S_IMODE(d.stat().st_mode) & 0o077 == 0
    page = cp.page("P", cp.figure(os.path.relpath(figs / "own.png", d)), fonts="embed")
    out = cp.write_private(d / "p.html", page)
    text = out.read_text()
    assert stat.S_IMODE(out.stat().st_mode) == 0o600 and 'src="data:image/png;base64,' in text
    assert not cp.local_refs(text)
    with pytest.raises(PermissionError, match="beyond its owner"):  # a group-readable figure
        cp.write_private(d / "q.html", cp.page("Q", cp.figure(os.path.relpath(figs / "pub.png", d)), fonts="embed"))
    cp.write_private(
        d / "q.html",
        cp.page("Q", cp.figure(os.path.relpath(figs / "pub.png", d)), fonts="embed"),
        require_private=False,
    )
    with pytest.raises(ValueError, match="self-contained"):  # linked fonts are local files
        cp.write_private(d / "r.html", site.page("r.html", "R", ""))
    with pytest.raises(PermissionError, match="make_private_dir"):
        cp.write_private(site.root / "s.html", cp.page("S", "", fonts="embed"))


def test_check_links_reports_missing_world_readable_and_owner_only(tmp_path):
    site, figs = _tree(tmp_path)
    (site.root / "a.html").write_text(
        f'<img src="{os.path.relpath(figs / "pub.png", site.root)}"><a href="gone.html">x</a>'
    )
    os.chmod(figs / "pub.png", 0o644)
    rep = cp.check_links(site.root, stop=tmp_path)
    assert not rep.ok and rep.missing == [(str(site.root / "a.html"), "gone.html")] and rep.world
    assert "MISSING" in rep.summary()


# -------------------------------------------------------------------------------------------------- explorers


def test_embed_rounds_and_maps_missing_values():
    out = ex.embed({"x": [0.1234567891, np.nan, np.inf, 2], "b": np.array([True, False])}, {"x": 3})
    assert out == {"x": [0.123, None, None, 2], "b": [1, 0]}
    json.loads(ex.dumps(out))
    with pytest.raises(ValueError):
        ex.dumps({"x": float("nan")})


def test_threshold_twin_counts_sums_and_denominator():
    data = {
        "p": [0.9, 0.6, 0.4, 0.95, None, 0.7],
        "subsets": {"a": [1, 1, 0, 0, 1, 1]},
        "flags": {"sn": [1, 0, 1, 1, 1, 1], "err": [1, 1, 1, 0, 1, 1]},
    }
    got = ex.threshold_summary(data, {"subset": "all", "t": 0.5, "require": []})
    assert got["n_den"] == 6 and got["n_above"] == 4 and got["sum_p"] == pytest.approx(3.55)
    got = ex.threshold_summary(data, {"subset": "all", "t": 0.5, "require": ["sn", "err"]})
    assert got == {"n_den": 6, "n_above": 2, "sum_p": pytest.approx(2.0)}
    got = ex.threshold_summary(data, {"subset": "a", "t": 0.8, "require": ["sn"]})
    assert got == {"n_den": 4, "n_above": 1, "sum_p": pytest.approx(1.6)}


def test_distribution_twin_matches_numpy_percentiles():
    rng = np.random.default_rng(3)
    v, s = rng.normal(3.0, 0.1, 500), rng.uniform(0, 60, 500)
    data = {"k": ex.embed({"v": v, "snr": s})}
    got = ex.distribution_summary(data, {"key": "k", "snr_min": 30.0})
    keep = s > 30.0
    assert got["n"] == int(keep.sum()) and got["median"] == pytest.approx(np.median(v[keep]), abs=1e-6)
    assert got["p16"] == pytest.approx(np.quantile(v[keep], 0.16), abs=1e-6)
    assert ex.distribution_summary(data, {"key": "k", "snr_min": 99.0}) == {"n": 0}


def test_switch_lookup_and_block():
    rows = [{"a": "x", "b": "1", "v": 0.1}, {"a": "x", "b": "2", "v": 0.2}, {"a": "y", "b": "1", "v": 0.3}]
    assert ex.lookup(rows, ["a", "b"], {"a": "x", "b": "2"})["v"] == 0.2
    assert ex.lookup(rows, ["a", "b"], {"a": "y", "b": "2"}) is None
    with pytest.raises(ValueError, match="rows"):
        ex.lookup(rows + [rows[0]], ["a", "b"], {"a": "x", "b": "1"})
    spec = {
        "knobs": [
            {"name": "a", "label": "A", "options": [("x", "X"), ("y", "Y")]},
            {"name": "b", "label": "B", "options": [("1", "one"), ("2", "two")]},
        ],
        "default": {"a": "x", "b": "1"},
        "outputs": [{"col": "v", "label": "v", "d": 2, "err": []}],
        "expected": {"v": 0.1},
        "tol": 1e-6,
        "source": "t.csv",
        "missing": "none",
    }
    h = ex.switch_block("sw", spec, rows, "t.csv")
    assert "id='sw-a'" in h and "reset to fiducial" in h and "Default state reproduces" in h
    with pytest.raises(ValueError, match="no row for the default"):
        ex.switch_block("sw", spec | {"default": {"a": "y", "b": "2"}}, rows, "t.csv")
    with pytest.raises(ValueError, match="not an option"):
        ex.switch_block("sw", spec | {"default": {"a": "z", "b": "1"}}, rows, "t.csv")


def test_blocks_render_once_per_id_with_style_from_the_theme():
    data = {"p": [0.2, 0.8], "subsets": {}, "flags": {"f": [1, 1]}}
    spec = {
        "subsets": [("all", "all")],
        "flags": [{"key": "f", "label": "F"}],
        "default": {"subset": "all", "t": 0.5, "require": ["f"]},
        "labels": {"above": "a", "sum": "s"},
        "xlabel": "P",
        "expected": {"n_den": 2, "n_above": 1, "sum_p": 1.0},
        "tol": 1e-4,
        "source": "x",
    }
    h = ex.threshold_block("pp", spec, data, "x.parquet")
    markup = re.sub(r"<script.*?</script>", "", h, flags=re.S)
    assert markup.count("id='pp-t'") == 1 and markup.count("id='pp-reset'") == 1 and "$t$" in markup
    assert "min='0.05' max='0.95' step='0.01'" in markup and not balanced(markup)
    assert json.dumps(list(cp.CYCLE)) in h and "size:17" in h and theme.FAMILY in h
    h2 = ex.threshold_block("qq", spec | {"t_range": (0.0, 1.0, 0.05), "t_label": "cut $p$"}, data, "x")
    assert "min='0' max='1' step='0.05'" in h2 and "cut $p$" in h2
    assert ex.head().count("<script src=") == 1


def test_plotly_helpers():
    lay = ex.plotly_layout("x [dex]", "N", yaxis={"type": "log"}, height=300)
    assert lay["colorway"] == list(cp.CYCLE) and lay["yaxis"]["type"] == "log" and lay["yaxis"]["ticks"] == "inside"
    assert lay["height"] == 300 and lay["xaxis"]["title"]["text"] == "x [dex]"
    h = ex.plotly_figure("p1", [{"x": [1, 2], "y": [3, None]}], lay, caption="c")
    assert "Plotly.newPlot('p1'" in h and "<figcaption>c</figcaption>" in h
    with pytest.raises(ValueError):
        ex.plotly_figure("p2", [{"x": [float("nan")]}])


# --------------------------------------------------------------------------------------------------- markdown


def test_protect_math_keeps_latex_and_escaped_dollars():
    text, spans = cp.protect_math(r"a $x_1 * y_2$ and \$5 and $$\int_0^1 f$$ and \(a_b\)")
    assert len(spans) == 3 and "\\$5" in text and "_" not in re.sub(r"CRSMATH\d+X", "", text).replace("\\$5", "")


def test_markdown_renders_tables_and_leaves_math_alone():
    pytest.importorskip("mistune")
    out = cp.markdown("**bold** $a_b * c_d$\n\n| q | v |\n|---|---|\n| $x_1$ | 2 |\n")
    assert "<strong>bold</strong>" in out and "$a_b * c_d$" in out and "<table>" in out and "$x_1$" in out


# ---------------------------------------------------------------------------------------------------- browser


def test_browser_check_reaches_nested_tabs_and_wide_tables_scroll(tmp_path):
    """Tab buttons and figures inside hidden nested panes are reached; bare wide tables (pandas to_html) and grid
    columns do not widen the page on a phone. Skipped without node + playwright + Chromium."""
    from pathlib import Path

    from coruscant.pages.tools import browser

    browsers = Path(browser._env().get("PLAYWRIGHT_BROWSERS_PATH", "/nonexistent"))
    if not browser.available() or not any(browsers.glob("chromium*")):
        pytest.skip("no node / playwright / chromium in this environment")
    site, figs = _tree(tmp_path)
    import matplotlib.pyplot as plt

    plt.imsave(figs / "pub.png", np.zeros((40, 80)))  # a real image (the tree holds placeholders)
    fig = cp.figure(os.path.relpath(figs / "pub.png", site.root), "c")
    cells = "".join(f"<td>column_{i:02d}_1234567</td>" for i in range(30))
    wide = f"<table class='dataframe t'><tr>{cells}</tr></table>"  # pandas to_html, not wrapped
    inner = cp.tabs("fields", [("x", "X", fig), ("y", "Y", fig)])
    pair = f"<div class='pair'><div>{wide}</div>{fig}</div>"
    body = cp.tabs("main", [("a", "A", "<p>a</p>"), ("b", "B", inner)]) + wide + pair
    page = site.publish("n.html", site.page("n.html", "Nested", body, mathjax=False))
    rep = browser.check(page, tmp_path / "shot_n")
    assert rep["problems"] == [], rep["problems"]
    assert rep["tabs"] == 4 and len(rep["clicks"]) == 4 and rep["tabs_skipped"] == []
    assert rep["interactions"]["zoom"] == {"opened": True, "closed": True} and rep["narrow_overflow"] <= 2


def test_gallery_renders_cleanly_in_a_browser(tmp_path):
    """Headless Chromium on the example page: no errors, maths typeset, plots drawn, explorers green, tabs switch,
    fonts loaded. Skipped without node + playwright + a Chromium build (CI); needs network for MathJax / Plotly."""
    import importlib.util
    from pathlib import Path

    from coruscant.pages.tools import browser

    browsers = Path(browser._env().get("PLAYWRIGHT_BROWSERS_PATH", "/nonexistent"))
    if not browser.available() or not any(browsers.glob("chromium*")):
        pytest.skip("no node / playwright / chromium in this environment")
    spec = importlib.util.spec_from_file_location(
        "pages_gallery", Path(__file__).parents[1] / "scripts" / "pages_gallery.py"
    )
    gallery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gallery)
    index, alone = gallery.build(tmp_path / "site")
    for page in (index, alone):
        rep = browser.check(page, tmp_path / f"shot_{page.stem}")
        if any("request:" in e and "jsdelivr" in e for e in rep["errors"]):
            pytest.skip("no network access to cdn.jsdelivr.net")
        assert rep["problems"] == [], rep["problems"]
        assert rep["mathjax"] > 10 and rep["plots"] == 3 and rep["explorer_ok"] == 3 and rep["font_loaded"]
        assert rep["tabs"] == 3 and rep["toc"] >= 5 and rep["narrow_overflow"] <= 2
        assert set(rep["interactions"]) == {"sort", "zoom", "flow", "anchor"}
        assert all(all(v.values()) for v in rep["interactions"].values()), rep["interactions"]
