import numpy as np
import matplotlib.pyplot as plt
import logging
import warnings
import os
import shutil
import tempfile

from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
from typing import Optional, Dict, Any, Tuple, Union
from matplotlib import cbook, font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

STYLE_DIR = Path(__file__).resolve().parent / "styles"
FONT_DIR = Path(__file__).resolve().parent / "fonts"

# pdf.fonttype 42 subsets cmr10 with fontTools, which warns on its old head timestamps at every save
logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)


def register_fonts() -> None:
    """
    Register the bundled "Coruscant CM Serif" fonts (Computer Modern with a Unicode cmap, see fonts/FONTLOG.md)
    with matplotlib. Runs at import; registration is per process.
    """
    known = {entry.fname for entry in font_manager.fontManager.ttflist}
    for path in sorted(FONT_DIR.glob("*.ttf")):
        if str(path) not in known:
            font_manager.fontManager.addfont(str(path))


register_fonts()


def style_path(name: str) -> Path:
    """
    Path of a coruscant matplotlib style file.

    Parameters
    ----------
    name : str
        Style name, ``"light"`` (full style) or ``"dark"`` (colour layer, load on top of ``"light"``).

    Returns
    -------
    Path
        ``<package>/plots/styles/<name>.mplstyle``.
    """
    path = STYLE_DIR / f"{name}.mplstyle"
    if not path.is_file():
        raise FileNotFoundError(f"No coruscant style {name!r} in {STYLE_DIR}")
    return path


def _hide_grid_under_images(fig: Figure) -> None:
    # gridlines (zorder 0.5, axes.axisbelow) are drawn over zorder-0 imshow images
    for ax in fig.axes:
        if ax.images:
            ax.grid(False)


def style_paths(dark: bool = False) -> list:
    """
    Style files in load order for ``plt.style.use``: light, then the dark colour layer if ``dark``.

    Examples
    --------
    >>> plt.style.use(style_paths(dark=True))  # coruscant dark style without a PlotManager
    """
    return [style_path("light")] + ([style_path("dark")] if dark else [])


@lru_cache(maxsize=None)
def verify_usetex(
    latex_preamble: Optional[str] = None,
    test_expression: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Verify that matplotlib can render a minimal figure with ``text.usetex=True``.

    Parameters
    ----------
    latex_preamble : str, optional
        LaTeX preamble to test. If None, uses a conservative default preamble.
    test_expression : str
        Expression rendered in the validation figure.

    Returns
    -------
    tuple
        ``(True, None)`` when TeX rendering succeeds, otherwise ``(False, reason)``.
    """
    if latex_preamble is None:
        latex_preamble = " ".join(rf"\usepackage{{{package}}}" for package in ("amsmath", "amssymb", "amsfonts", "bm"))

    if test_expression is None:
        test_expression = r"$\alpha + \bm{\beta} \in \mathbb{R}$"

    if shutil.which("latex") is None:
        return False, "latex executable not found on PATH"

    rc_settings = {
        "text.usetex": True,
        "text.latex.preamble": latex_preamble,
    }

    try:
        with tempfile.TemporaryDirectory() as temp_dir, plt.rc_context(rc=rc_settings):
            output_path = Path(temp_dir) / "usetex-check.png"
            fig = Figure(figsize=(1.0, 1.0))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            ax.plot([0.0, 1.0], [0.0, 1.0])
            ax.set_title(test_expression)
            ax.set_xlabel(test_expression)
            fig.savefig(output_path)
            fig.clear()
    except Exception as error:
        return False, str(error)

    return True, None


def plot_settings(custom_settings: Optional[Dict[str, Any]] = None, dark: bool = False):
    """
    Set up consistent plot settings for all figures (global rcParams).

    Resets matplotlib to its defaults, loads ``styles/light.mplstyle`` (plus ``styles/dark.mplstyle`` if ``dark``),
    then applies ``custom_settings`` on top.

    Parameters
    ----------
    custom_settings : dict, optional
        Custom rcParams to override the style, if needed.
    dark : bool
        Use the dark colour layer (dark background, light text). Default is False.
    """
    plt.rcdefaults()
    plt.style.use([str(path) for path in style_paths(dark)])

    default_settings = dict(custom_settings or {})

    if default_settings.get("text.usetex", False):
        latex_preamble = default_settings.get("text.latex.preamble")
        if isinstance(latex_preamble, (list, tuple)):
            latex_preamble = " ".join(str(item) for item in latex_preamble)
        elif latex_preamble is not None:
            latex_preamble = str(latex_preamble)

        latex_ok, latex_reason = verify_usetex(latex_preamble=latex_preamble)

        if latex_ok:
            default_settings["text.latex.preamble"] = latex_preamble or " ".join(
                rf"\usepackage{{{package}}}" for package in ("amsmath", "amssymb", "amsfonts", "bm")
            )
        else:
            warnings.warn(
                "text.usetex was requested but TeX rendering is unavailable; "
                f"falling back to matplotlib text. Reason: {latex_reason}",
                UserWarning,
                stacklevel=2,
            )
            default_settings["text.usetex"] = False
            default_settings.pop("text.latex.preamble", None)

    plt.rcParams.update(default_settings)


class PlotManager:
    """
    PlotManager wraps matplotlib figure creation for consistent styling,
    saving, and management across all plots in the project.
    """

    def __init__(
        self,
        root: str = "figures/",
        default_figsize: Tuple[float, float] = (10, 8),
        default_dpi: int = 300,
        overwrite: bool = False,
        show: bool = False,
        custom_settings: Optional[Dict[str, Any]] = None,
        dark: bool = False,
    ):
        """
        Initialize the PlotManager and apply the coruscant style to the global rcParams.

        Parameters
        ----------
        root : str
            Root directory for saving figures.
        default_figsize : tuple
            Default figure size (width, height)
        default_dpi : int
            Default DPI for figures.
        overwrite : bool
            Default overwrite behavior for existing files when saving plots.
            If False, raises FileExistsError if a file already exists.
        show : bool
            Default behavior for displaying plots interactively, for example in Jupyter notebooks.
        custom_settings : dict, optional
            Custom rcParams to override the style.
        dark : bool
            Dark style (light style + dark colour layer). Default is False. The style is global: the last
            PlotManager created (or plot_settings call) sets it for every later figure.
        """
        self.root = Path(root)
        self.default_figsize = default_figsize
        self.default_dpi = default_dpi
        self.overwrite = overwrite
        self.show = show
        self.custom_settings = custom_settings or {}
        self.dark = dark

        self.root.mkdir(parents=True, exist_ok=True)

        # assert user has write permissions
        if not self.root.is_dir() or not os.access(self.root, os.W_OK):
            raise PermissionError(f"Cannot write to directory: {self.root}")

        # apply plot settings
        plot_settings(custom_settings, dark=dark)

    @contextmanager
    def make_plot(
        self,
        name: str,
        figsize: Optional[Tuple[float, float]] = None,
        dpi: Optional[int] = None,
        formats: Union[str, list] = "png",
        tight_layout: bool = True,
        bbox_inches: str = "tight",
        facecolor: Optional[str] = None,
        nrows: int = 1,
        ncols: int = 1,
        custom_layout: bool = False,
        add_labels: bool = False,
        label_position: str = "upper left",
        **subplot_kwargs,
    ):
        """
        Context manager for creating plots.

        Parameters
        ----------
        name : str
            Name of the plot (without extension)
        figsize : tuple, optional
            Figure size (width, height). Default is PlotManager's default_figsize.
        dpi : int, optional
            DPI for the figure. Default is PlotManager's default_dpi.
        formats : str or list
            File format(s) to save ('png', 'pdf', 'svg', etc.).
            If None, no files will be saved. Default is 'png'.
        tight_layout : bool
            Whether to use tight_layout(). Default is True.
        bbox_inches : str
            bbox_inches parameter for savefig. Default is 'tight'.
        facecolor : str, optional
            Figure and saved-file background. Default None uses the style (white, or 1a1a19 if dark).
        nrows, ncols : int
            Number of subplot rows and columns. Default is 1 for both.
        custom_layout : bool
            If True, yields only the figure for custom subplot arrangements. Default is False.
        add_labels : bool
            Whether to add (a), (b), (c), etc. labels to subplots. Default is False.
        label_position : str
            Position of the labels ('upper left', 'upper right', etc.). Default is 'upper left'.
        **subplot_kwargs
            Additional arguments passed to plt.subplots()

        Notes
        -----
        Before saving, gridlines are turned off on axes holding an ``imshow`` image (they would be drawn over it).

        Yields
        ------
        fig, ax : matplotlib Figure and Axes objects
            If custom_layout=True, yields only fig
            If nrows=ncols=1 (default), ax is a single Axes object
            Otherwise, ax is a numpy array of Axes objects

        Examples
        --------
        >>> pm = PlotManager()
        >>> # Single plot
        >>> with pm.make_plot('my_plot') as (fig, ax):
        ...     ax.plot(x, y)
        ...     ax.set_xlabel('my_x_label')
        ...     ax.set_ylabel('my_y_label')

        >>> # Subplot grid with automatic labeling
        >>> with pm.make_plot('subplots', nrows=2, ncols=2, add_labels=True) as (fig, axes):
        ...     for i, ax in enumerate(axes.flat):
        ...         ax.plot(x, y[i])
        ...         ax.set_title(f'Plot {i+1}')

        >>> # Complex layout (custom subplot arrangement)
        >>> with pm.make_plot('custom_layout', custom_layout=True) as fig:
        ...     ax1 = fig.add_subplot(2, 2, 1)
        ...     ax2 = fig.add_subplot(2, 2, 2)
        ...     ax3 = fig.add_subplot(2, 1, 2)  # spans bottom row
        ...     ax1.plot(x, y1)
        ...     ax2.plot(x, y2)
        ...     ax3.plot(x, y3)
        """

        figsize = figsize or self.default_figsize
        dpi = dpi or self.default_dpi
        formats = [formats] if isinstance(formats, str) else formats

        # keep file paths empty if formats is None
        file_paths = []
        if formats is not None:
            for fmt in formats:
                file_path = self.root / f"{name}.{fmt}"
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_paths.append(file_path)
                if not self.overwrite and file_path.exists():
                    raise FileExistsError(
                        f"Figure {file_path} already exists. Set overwrite=True in PlotManager to overwrite it."
                    )

        # None -> figure.facecolor / savefig.facecolor from the style
        face_kw = {} if facecolor is None else {"facecolor": facecolor}

        fig, ax = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=figsize,
            dpi=dpi,
            **face_kw,
            **subplot_kwargs,
        )

        # for complex layouts, remove default axes and yield only the figure
        if custom_layout:
            if isinstance(ax, np.ndarray):
                for axis in ax.flat:
                    axis.remove()
            else:
                ax.remove()

            try:
                yield fig

                _hide_grid_under_images(fig)
                if tight_layout:
                    try:
                        fig.tight_layout()
                    except Exception as e:
                        warnings.warn(f"tight_layout failed: {e}")

                saved_paths = []
                for file_path in file_paths:
                    fig.savefig(
                        file_path,
                        bbox_inches=bbox_inches,
                        dpi=dpi,
                        edgecolor="none",
                        **face_kw,
                    )
                    saved_paths.append(file_path)

                if self.show:
                    plt.show()

            finally:
                plt.close(fig)
        else:
            try:
                yield fig, ax

                if add_labels and (nrows > 1 or ncols > 1):
                    add_subplot_labels(ax, position=label_position)

                _hide_grid_under_images(fig)
                if tight_layout:
                    fig.tight_layout()

                saved_paths = []
                for file_path in file_paths:
                    fig.savefig(
                        file_path,
                        bbox_inches=bbox_inches,
                        dpi=dpi,
                        edgecolor="none",
                        **face_kw,
                    )
                    saved_paths.append(file_path)

                if self.show:
                    plt.show()

            finally:
                plt.close(fig)

    def make_subplots(
        self,
        name: str,
        nrows: int,
        ncols: int,
        figsize: Optional[Tuple[float, float]] = None,
        add_labels: bool = True,
        label_position: str = "upper left",
        **kwargs,
    ):
        """
        Backward compatibility method for creating subplot grids with automatic labeling.
        This is now just a wrapper around make_plot with add_labels=True.

        Parameters
        ----------
        name : str
            Name of the plot (without extension)
        nrows, ncols : int
            Number of subplot rows and columns
        figsize : tuple, optional
            Figure size (width, height). If None, auto-calculates based on grid size
        add_labels : bool
            Whether to add (a), (b), (c), etc. labels to subplots
        label_position : str
            Position of the labels ('upper left', 'upper right', etc.)
        **kwargs
            Additional arguments passed to make_plot

        Returns
        -------
        context manager
            Context manager that yields (fig, axes)

        Examples
        --------
        >>> pm = PlotManager()
        >>> with pm.make_subplots('correlation_grid', 2, 2) as (fig, axes):
        ...     for i, ax in enumerate(axes.flat):
        ...         ax.plot(x, y[i])
        ...         ax.set_title(f'Dataset {i+1}')
        """
        return self.make_plot(
            name,
            nrows=nrows,
            ncols=ncols,
            figsize=figsize,
            add_labels=add_labels,
            label_position=label_position,
            **kwargs,
        )

    def save_current_figure(self, name: str, formats: Union[str, list] = "png", **kwargs):
        """
        Save the current matplotlib figure.

        Parameters
        ----------
        name : str
            Name of the plot (without extension)
        formats : str or list
            File format(s) to save
        **kwargs
            Additional arguments passed to savefig

        Returns
        -------
        list or str
            Path(s) to saved file(s)
        """
        formats = [formats] if isinstance(formats, str) else formats

        # Check for existing files
        file_paths = []
        for fmt in formats:
            file_path = self.root / f"{name}.{fmt}"
            file_paths.append(file_path)
            if not self.overwrite and file_path.exists():
                raise FileExistsError(
                    f"Figure {file_path} already exists. Set overwrite=True in PlotManager to overwrite it."
                )

        _hide_grid_under_images(plt.gcf())
        saved_paths = []
        for file_path in file_paths:
            plt.savefig(file_path, **kwargs)
            saved_paths.append(file_path)

        return saved_paths[0] if len(saved_paths) == 1 else saved_paths


def add_subplot_labels(
    axes: np.ndarray,
    labels: Optional[list] = None,
    position: str = "upper left",
    **text_kwargs,
):
    """
    Add labels (a), (b), (c), etc. to subplots.

    Parameters
    ----------
    axes : numpy array
        Array of matplotlib axes
    labels : list, optional
        Custom labels (defaults to alphabetical)
    position : str
        Position of the label ('upper left', 'upper right', 'lower left', 'lower right'); the label is anchored
        by that corner, so it stays inside the panel.
    **text_kwargs
        Additional arguments passed to ax.text()
    """
    axes_flat = axes.flatten()

    if labels is None:
        labels = [f"({chr(97 + i)})" for i in range(len(axes_flat))]

    # (x, y, ha, va) in axes coordinates
    position_map = {
        "upper left": (0.04, 0.96, "left", "top"),
        "upper right": (0.96, 0.96, "right", "top"),
        "lower left": (0.04, 0.04, "left", "bottom"),
        "lower right": (0.96, 0.04, "right", "bottom"),
    }

    x, y, ha, va = position_map.get(position, position_map["upper left"])
    xy = (x, y)

    text_kw = {
        "transform": None,
        "fontsize": 16,
        "fontweight": "bold",
        "horizontalalignment": ha,
        "verticalalignment": va,
    }
    text_kw.update(cbook.normalize_kwargs(text_kwargs, Text))

    for ax, label in zip(axes_flat, labels):
        # each panel's own axes coordinates unless the caller passed a transform
        kw = {**text_kw, "transform": text_kw["transform"] or ax.transAxes}
        ax.text(xy[0], xy[1], label, **kw)
