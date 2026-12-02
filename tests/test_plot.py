"""Tests for coruscant plotting helpers."""

import shutil
import warnings
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from fontTools.ttLib import TTFont
from matplotlib import font_manager
from matplotlib.colors import to_hex
from matplotlib.image import imread

import coruscant.plots.plot as plot_module
from coruscant.plots import PlotManager, add_subplot_labels, palette


@pytest.fixture(autouse=True)
def reset_matplotlib_state() -> None:
    """Reset matplotlib state between tests."""
    plt.rcdefaults()
    plot_module.verify_usetex.cache_clear()
    yield
    plt.close("all")
    plt.rcdefaults()
    plot_module.verify_usetex.cache_clear()


def test_verify_usetex_reports_missing_latex() -> None:
    """The explicit usetex probe should explain why TeX rendering is unavailable."""
    with mock.patch.object(plot_module.shutil, "which", return_value=None):
        available, reason = plot_module.verify_usetex()

    assert not available
    assert reason == "latex executable not found on PATH"


def test_plot_settings_falls_back_when_usetex_is_unavailable() -> None:
    """Explicit usetex requests should downgrade cleanly when validation fails."""
    with mock.patch.object(
        plot_module,
        "verify_usetex",
        return_value=(False, "latex executable not found on PATH"),
    ):
        with pytest.warns(UserWarning, match="falling back to matplotlib text"):
            plot_module.plot_settings({"text.usetex": True})

    assert not plt.rcParams["text.usetex"]


def test_plot_manager_writes_figures_to_output_dir() -> None:
    """PlotManager should save figures to the configured test output directory."""
    output_dir = Path(__file__).resolve().parent / "out" / "test_plot_manager_writes_figures_to_output_dir"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manager = PlotManager(
        root=str(output_dir),
        overwrite=True,
        custom_settings={"text.usetex": False},
    )

    with manager.make_plot("line_plot") as (_, ax):
        ax.plot([0.0, 1.0], [1.0, 0.0])
        ax.set_title("line plot")

    assert (output_dir / "line_plot.png").exists()


def test_add_subplot_labels_adds_one_label_per_axis() -> None:
    """Each subplot should receive exactly one panel label."""
    fig, axes = plt.subplots(ncols=2)

    add_subplot_labels(axes)

    assert [axis.texts[0].get_text() for axis in axes] == ["(a)", "(b)"]
    plt.close(fig)


def test_add_subplot_labels_places_each_label_in_its_own_panel() -> None:
    """Each label uses its own panel's axes coordinates, so it is drawn inside that panel."""
    fig, axes = plt.subplots(nrows=2, ncols=2)

    add_subplot_labels(axes)

    for axis in axes.flat:
        text = axis.texts[0]
        assert text.get_transform() == axis.transAxes
        fig.canvas.draw()
        assert axis.get_window_extent().contains(*text.get_window_extent().get_points().mean(axis=0))
    plt.close(fig)


def test_add_subplot_labels_keeps_an_explicit_transform() -> None:
    """A transform given by the caller is used for every label."""
    fig, axes = plt.subplots(ncols=2)

    add_subplot_labels(axes, transform=fig.transFigure)

    assert all(axis.texts[0].get_transform() == fig.transFigure for axis in axes)
    plt.close(fig)


def _out_dir(name: str) -> Path:
    """Fresh per-test directory under tests/out (gitignored)."""
    output_dir = Path(__file__).resolve().parent / "out" / name
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    return output_dir


def test_style_files_exist() -> None:
    """Both style files resolve, and an unknown style name raises."""
    assert plot_module.style_path("light").is_file()
    assert plot_module.style_path("dark").is_file()
    assert plot_module.style_paths(dark=True) == [plot_module.style_path("light"), plot_module.style_path("dark")]
    with pytest.raises(FileNotFoundError):
        plot_module.style_path("neon")


def test_plot_settings_applies_light_style() -> None:
    """Default settings come from light.mplstyle."""
    plot_module.plot_settings()

    assert plt.rcParams["font.serif"][0] == "Coruscant CM Serif"
    assert plt.rcParams["axes.formatter.use_mathtext"]
    assert plt.rcParams["axes.spines.top"] and plt.rcParams["xtick.top"]
    assert to_hex(plt.rcParams["figure.facecolor"]) == "#ffffff"
    assert to_hex(plt.rcParams["axes.prop_cycle"].by_key()["color"][0]) == "#2a78d6"


def test_plot_settings_dark_layers_on_light() -> None:
    """dark=True swaps the colours and keeps the light fonts and ticks."""
    plot_module.plot_settings(dark=True)

    assert to_hex(plt.rcParams["figure.facecolor"]) == "#1a1a19"
    assert to_hex(plt.rcParams["savefig.facecolor"]) == "#1a1a19"
    assert to_hex(plt.rcParams["text.color"]) == "#f0efec"
    assert plt.rcParams["font.serif"][0] == "Coruscant CM Serif"
    assert plt.rcParams["xtick.direction"] == "in"


def test_custom_settings_override_style() -> None:
    """custom_settings win over both style layers."""
    PlotManager(
        root=str(_out_dir("test_custom_settings_override_style")),
        dark=True,
        custom_settings={"axes.labelsize": 11, "figure.facecolor": "red"},
    )

    assert plt.rcParams["axes.labelsize"] == 11
    assert to_hex(plt.rcParams["figure.facecolor"]) == "#ff0000"


@pytest.mark.parametrize("dark, background", [(False, "#ffffff"), (True, "#1a1a19")])
def test_make_plot_saves_style_background(dark: bool, background: str) -> None:
    """Saved PNGs take the style background (no hard-coded white)."""
    output_dir = _out_dir(f"test_make_plot_saves_style_background_{dark}")
    manager = PlotManager(root=str(output_dir), overwrite=True, dark=dark, default_dpi=50)

    with manager.make_plot("line", figsize=(3, 2)) as (fig, ax):
        ax.plot([0.0, 1.0], [1.0, 0.0])
    with manager.make_plot("panels", figsize=(3, 2), custom_layout=True) as fig:
        fig.add_subplot(111).plot([0.0, 1.0])

    for name in ("line", "panels"):
        corner = imread(output_dir / f"{name}.png")[0, 0, :3]
        assert to_hex(corner) == background


def test_make_plot_keeps_explicit_facecolor() -> None:
    """An explicit facecolor still overrides the style."""
    output_dir = _out_dir("test_make_plot_keeps_explicit_facecolor")
    manager = PlotManager(root=str(output_dir), overwrite=True, dark=True, default_dpi=50)

    with manager.make_plot("line", figsize=(3, 2), facecolor="white") as (fig, ax):
        ax.plot([0.0, 1.0], [1.0, 0.0])

    assert to_hex(imread(output_dir / "line.png")[0, 0, :3]) == "#ffffff"


def test_styles_have_eight_colours_and_no_figsize() -> None:
    """8-colour cycles (C0-C2 blue, orange, green); figure size is left to PlotManager; TrueType fonts in PDFs."""
    plot_module.plot_settings()
    light = [to_hex(c) for c in plt.rcParams["axes.prop_cycle"].by_key()["color"]]
    assert light[:4] == ["#2a78d6", "#eb6834", "#1baf7a", "#c42d82"] and len(light) == 8
    assert list(plt.rcParams["figure.figsize"]) == list(matplotlib.rcParamsDefault["figure.figsize"])
    assert plt.rcParams["pdf.fonttype"] == 42 and plt.rcParams["savefig.dpi"] == 300

    plot_module.plot_settings(dark=True)
    dark = [to_hex(c) for c in plt.rcParams["axes.prop_cycle"].by_key()["color"]]
    assert dark[:4] == ["#3987e5", "#d95926", "#24d49e", "#b23675"] and len(dark) == 8
    for key in ("hatch.color", "patch.edgecolor", "boxplot.boxprops.color", "boxplot.flierprops.markeredgecolor"):
        assert to_hex(plt.rcParams[key]) == "#f0efec"


def test_make_plot_hides_grid_on_image_axes_only() -> None:
    """Gridlines are dropped where an imshow image sits, kept on line axes."""
    manager = PlotManager(root=str(_out_dir("test_make_plot_hides_grid_on_image_axes_only")), overwrite=True)

    with manager.make_plot("mixed", ncols=2, figsize=(4, 2), dpi=50) as (fig, axes):
        axes[0].plot([0.0, 1.0])
        axes[1].imshow([[0.0, 1.0], [1.0, 0.0]])

    assert any(line.get_visible() for line in axes[0].get_xgridlines())
    assert not any(line.get_visible() for line in axes[1].get_xgridlines())


@pytest.mark.parametrize("position", ["upper left", "upper right", "lower left", "lower right"])
def test_add_subplot_labels_stay_inside_panel(position: str) -> None:
    """Each corner anchors the label by that corner, so the whole label is inside the axes."""
    plot_module.plot_settings()
    fig, axes = plt.subplots(ncols=2, figsize=(4, 2))

    add_subplot_labels(axes, position=position)

    fig.canvas.draw()
    for axis in axes:
        text = axis.texts[0]
        assert text.get_ha() == position.split()[1] and text.get_va() == ("top" if "upper" in position else "bottom")
        box, frame = text.get_window_extent(), axis.get_window_extent()
        assert frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1
    plt.close(fig)


def test_add_subplot_labels_accepts_alignment_aliases() -> None:
    """ha / va passed by the caller override the corner defaults without alias clashes."""
    fig, axes = plt.subplots(ncols=2)

    add_subplot_labels(axes, ha="center", va="center")

    assert all(axis.texts[0].get_ha() == "center" and axis.texts[0].get_va() == "center" for axis in axes)
    plt.close(fig)


def test_saved_pdf_embeds_truetype_fonts() -> None:
    """pdf.fonttype 42: no Type 3 fonts in saved PDFs."""
    output_dir = _out_dir("test_saved_pdf_embeds_truetype_fonts")
    manager = PlotManager(root=str(output_dir), overwrite=True)

    with manager.make_plot("line", figsize=(3, 2), formats="pdf") as (fig, ax):
        ax.plot([0.0, 1.0], [1.0, -1.0])
        ax.set_xlabel(r"$\theta$ [arcmin]")

    data = (output_dir / "line.pdf").read_bytes()
    assert b"/Type3" not in data and b"/CIDFontType2" in data


@pytest.mark.parametrize("dark", [False, True])
def test_colour_cycle_pairs_are_distinct(dark: bool) -> None:
    """Every pair of the 8 cycle colours clears the normal-vision and colour-blind Delta E floors."""
    plot_module.plot_settings(dark=dark)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    normal, cvd = palette.min_pair_distances(colors)

    assert normal >= palette.NORMAL_FLOOR and cvd >= palette.CVD_FLOOR


def test_delta_e_reference_values() -> None:
    """OKLab Delta E: zero for identical colours, 100 for black-white; the old orange/red pair is under the floor."""
    assert palette.delta_e("ffffff", "#ffffff") == pytest.approx(0.0)
    assert palette.delta_e("black", "white") == pytest.approx(100.0, abs=0.01)
    assert palette.delta_e("eb6834", "e34948") < palette.NORMAL_FLOOR


def test_serif_font_maps_ascii_symbols() -> None:
    """The style's text font draws < > _ | { } \\ " as themselves (cmr10's OT1 layout swaps them)."""
    plot_module.plot_settings()
    path = font_manager.findfont(font_manager.FontProperties(family=["serif"]), fallback_to_default=False)
    cmap = TTFont(path).getBestCmap()

    assert Path(path).parent == plot_module.FONT_DIR
    expected = {
        "<": "less",
        ">": "greater",
        "_": "underscore",
        "|": "bar",
        "{": "braceleft",
        "}": "braceright",
        "\\": "backslash",
        '"': "quotedbl",
    }
    assert {ch: cmap.get(ord(ch)) for ch in expected} == expected


@pytest.mark.parametrize(
    ("weight", "style", "suffix"),
    [
        ("normal", "normal", "regular"),
        ("bold", "normal", "bold"),
        ("normal", "italic", "italic"),
        ("bold", "italic", "bold-italic"),
    ],
)
def test_bold_and_italic_resolve_to_their_own_files(weight: str, style: str, suffix: str) -> None:
    """Bold and italic text use the matching bundled face, not the regular one."""
    plot_module.plot_settings()
    prop = font_manager.FontProperties(family=["serif"], weight=weight, style=style)

    assert Path(font_manager.findfont(prop)).name == f"coruscant-cm-serif-{suffix}.ttf"


def test_symbols_render_and_embed_as_truetype() -> None:
    """Plain-text symbols render without warnings; the bundled font is embedded as TrueType in PDFs."""
    output_dir = _out_dir("test_symbols_render_and_embed_as_truetype")
    manager = PlotManager(root=str(output_dir), overwrite=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with manager.make_plot("symbols", figsize=(4, 2), formats="pdf") as (fig, ax):
            ax.set_xlabel("S/N > 5, z < 2, Z_BEST | {x}")
            ax.set_title("bold", fontweight="bold")

    data = (output_dir / "symbols.pdf").read_bytes()
    assert b"CoruscantCMSerif-Regular" in data and b"CoruscantCMSerif-Bold" in data
    assert b"/FontFile2" in data and b"/FontFile3" not in data


def _ink_at_100_dpi(text: str) -> float:
    fig = plt.figure(figsize=(4, 0.5), dpi=100)
    fig.text(0.01, 0.3, text, fontsize=13)
    fig.canvas.draw()
    ink = 255 - np.asarray(fig.canvas.buffer_rgba())[..., 0].astype(float)
    plt.close(fig)
    return float(ink.sum())


def test_text_is_not_autohinted_bold_at_screen_dpi() -> None:
    """No autohinting of the hint-less bundled font (it drew Z z t bold at 100 dpi): ink within 3 % of unhinted."""
    plot_module.plot_settings()
    assert matplotlib.rcParams["text.hinting"] == "no_autohint"
    text = "SILVER_PHOTOZ Zz tT"
    styled = _ink_at_100_dpi(text)
    with plt.rc_context({"text.hinting": "no_hinting"}):
        unhinted = _ink_at_100_dpi(text)
    assert abs(styled / unhinted - 1) < 0.03


def test_non_ascii_glyphs_fall_back_to_stix() -> None:
    """Glyphs missing from the serif font (≥) come from STIX instead of rendering as boxes."""
    plot_module.plot_settings()
    fig, ax = plt.subplots(figsize=(3, 1))
    ax.set_xlabel("[Å] ≥ 2, 3×10, 5 μm, 1–2")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.canvas.draw()
    plt.close(fig)
