"""Example figures in the coruscant light and dark styles, and a side-by-side HTML page.

    module load texlive/2024   # optional, for the usetex figure
    pixi run python scripts/style_gallery.py [--out DIR]  ->  DIR/{light,dark}/<name>.{png,pdf}, DIR/index.html
                                                          (default DIR = docs/style)

Every figure goes through PlotManager. Hard-coded "k" / grey appear where repos use them, to show what dark mode
does to them.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, to_hex, to_rgba  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from coruscant.plots import PlotManager, add_subplot_labels, plot_settings, verify_usetex  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "style"
FORMATS = ["png", "pdf"]
DPI = 150

SECTIONS = {
    "Basics": ["baseline", "cycle", "errorbars", "loglog"],
    "Layouts and annotations": ["ratio", "inset", "secondary", "corner", "labels", "panels", "density", "usetex"],
}
CAPTIONS = {
    "baseline": "A plain <code>make_plot</code> call with the manager defaults (10 x 8 in): errorbars, a line, "
    "axis labels, legend.",
    "cycle": "Colour cycle C0-C7: every pair OKLab Delta E >= 15 for normal vision and >= 8 for simulated "
    "protan / deutan / tritan vision (<code>coruscant.plots.palette</code>, enforced by the tests). C8 wraps back to C0.",
    "errorbars": "Data vs model: errorbars, model band, grey scale-cut shading. Data A and the zero line use "
    'hard-coded <code>color="k"</code>, the shading <code>"0.9"</code>: dark mode cannot fix those.',
    "loglog": "Log-log spectra with minor ticks; mathtext labels in Computer Modern.",
    "ratio": "Data + residual panel: <code>nrows=2, sharex=True, gridspec_kw={'height_ratios': [3, 1]}</code>, "
    "<code>tight_layout=False</code> + <code>fig.subplots_adjust(hspace=0)</code> (tight_layout would reopen the "
    "gap), <code>add_labels=True</code>.",
    "inset": "Inset zoom (<code>ax.inset_axes</code> + <code>indicate_inset_zoom</code>) and arrow annotations. "
    "The inset gets <code>tick_params(labelsize=11)</code> and no grid; style sizes are too big for a small inset. "
    "TeX commands such as <code>\\AA</code> only work inside math (<code>[$\\mathrm{\\AA}$]</code>), or type Å.",
    "secondary": "Secondary top axis (<code>ax.secondary_xaxis</code>, lookback time from astropy Planck18). The "
    "style draws ticks on all four sides, so the primary top ticks are switched off "
    "(<code>tick_params(which='both', top=False)</code>), otherwise they double the secondary ticks; explicit "
    "ticks and no minor ticks on the non-linear top axis.",
    "corner": "Corner plot through <code>custom_layout=True</code> + <code>fig.add_gridspec</code>: 1D marginals and "
    "68/95 % contours of two chains, legend in the empty panel.",
    "labels": "Panel labels in all four corners (<code>add_subplot_labels(..., position=...)</code>), symlog axis "
    "with an arrow annotation, boxplot, legend with title and two columns, fraction in a label, text box with "
    "plain-text symbols (&lt; &gt; _ | in the Coruscant CM Serif text font; ≥ comes from STIX).",
    "panels": "<code>add_labels=True</code> on a 2x2 grid: filled + hatched histograms, scatter, step CDFs, "
    "categorical bars. Labels are anchored by their corner, so they stay inside the frame.",
    "density": "Hexbin and imshow, each with a colorbar (<code>image.cmap = plasma</code>). The manager drops the "
    "grid on the imshow panel; the y = x line is hard-coded black.",
    "usetex": "The errorbars figure with <code>custom_settings={'text.usetex': True}</code> (LaTeX, texlive/2024), "
    "for comparison with the mathtext version above.",
}


def fig_baseline(pm: PlotManager, rng: np.random.Generator) -> None:
    x = np.linspace(0.0, 10.0, 25)
    y = 2.0 + 0.5 * x + rng.normal(0.0, 0.6, x.size)
    with pm.make_plot("baseline", formats=FORMATS) as (fig, ax):
        ax.errorbar(x, y, yerr=0.6, fmt="o", label="data")
        ax.plot(x, 2.0 + 0.5 * x, label="model")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.legend()


def fig_cycle(pm: PlotManager) -> None:
    x = np.linspace(0.0, 2.0 * np.pi, 200)
    with pm.make_plot("cycle", figsize=(8, 5.5), formats=FORMATS) as (fig, ax):
        for i in range(8):
            ax.plot(x, 0.35 * np.sin(x + 0.6 * i) + i, label=f"C{i}")
        ax.set_xlabel(r"$x$ [rad]")
        ax.set_ylabel(r"offset + $0.35\,\sin(x + \phi)$")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))


def fig_errorbars(pm: PlotManager, rng: np.random.Generator, name: str = "errorbars") -> None:
    theta_f = np.geomspace(1.0, 250.0, 300)
    theta = np.geomspace(1.5, 200.0, 14)

    def model(t: np.ndarray) -> np.ndarray:
        return 2.2 * t**0.25 * np.exp(-t / 120.0)

    sig = 0.08 * model(theta) + 0.05
    data_a = model(theta) + rng.normal(0.0, sig)
    data_b = 1.05 * model(theta) + rng.normal(0.0, sig)
    with pm.make_plot(name, figsize=(8, 5.5), formats=FORMATS) as (fig, ax):
        for lo, hi in ((1.0, 7.13), (56.52, 250.0)):
            ax.axvspan(lo, hi, color="0.9", lw=0, zorder=0)
        ax.fill_between(theta_f, 0.9 * model(theta_f), 1.1 * model(theta_f), color="C0", alpha=0.25, lw=0)
        ax.plot(theta_f, model(theta_f), color="C0", label="model")
        ax.errorbar(theta, data_a, yerr=sig, fmt="D", color="k", ms=5, capsize=1.5, label="data A")
        ax.errorbar(theta, data_b, yerr=sig, fmt="o", color="C1", ms=5, capsize=1.5, label="data B")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(1.0, 250.0)
        ax.set_xlabel(r"$\theta$ [arcmin]")
        ax.set_ylabel(r"$\theta\,\xi_+\ [10^{-4}\,{\rm arcmin}]$")
        ax.legend(loc="lower left")


def fig_loglog(pm: PlotManager) -> None:
    k = np.geomspace(1e-3, 10.0, 500)
    wiggles = 1.0 + 0.06 * np.sin(150.0 * k) * np.exp(-((k / 0.25) ** 2))
    p_lin = 2e4 * (k / 0.02) / (1.0 + (k / 0.02) ** 2.7) * wiggles
    p_nl = p_lin * (1.0 + (k / 0.25) ** 1.6)
    p_fb = p_nl * (1.0 - 0.25 / (1.0 + (2.0 / k) ** 2))
    with pm.make_plot("loglog", figsize=(8, 5.5), formats=FORMATS) as (fig, ax):
        ax.loglog(k, p_lin, label="linear")
        ax.loglog(k, p_nl, label="non-linear")
        ax.loglog(k, p_fb, ls="--", label="non-linear + feedback")
        ax.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
        ax.set_ylabel(r"$P(k)\ [h^{-3}\,{\rm Mpc}^3]$")
        ax.legend(loc="lower left")


def fig_ratio(pm: PlotManager, rng: np.random.Generator) -> None:
    theta_f = np.geomspace(0.5, 300.0, 300)
    theta = np.geomspace(0.7, 250.0, 16)

    def model(t: np.ndarray) -> np.ndarray:
        return 3.0 * t**-0.7

    frac = 0.07
    data = model(theta) * (1.0 + rng.normal(0.0, frac, theta.size))
    with pm.make_plot(
        "ratio",
        nrows=2,
        sharex=True,
        figsize=(8, 7),
        tight_layout=False,
        add_labels=True,
        label_position="upper right",
        gridspec_kw={"height_ratios": [3, 1]},
        formats=FORMATS,
    ) as (fig, (top, bottom)):
        fig.subplots_adjust(hspace=0)
        top.loglog(theta_f, model(theta_f), label="model")
        top.errorbar(theta, data, yerr=frac * model(theta), fmt="o", ms=5, capsize=1.5, label="data")
        top.set_ylabel(r"$\xi_+(\theta)$")
        top.legend(loc="lower left")
        bottom.axhline(0.0, color="C0")
        bottom.fill_between(theta_f, -frac, frac, color="C0", alpha=0.2, lw=0)
        bottom.errorbar(theta, data / model(theta) - 1.0, yerr=frac, fmt="o", ms=5, capsize=1.5, color="C1")
        bottom.set_ylim(-0.25, 0.25)
        bottom.set_xlabel(r"$\theta$ [arcmin]")
        bottom.set_ylabel(r"$\Delta\xi_+/\xi_+$")


def fig_inset(pm: PlotManager, rng: np.random.Generator) -> None:
    wave = np.linspace(3700.0, 7000.0, 4000)

    def line(w0: float, amp: float, sigma: float = 3.5) -> np.ndarray:
        return amp * np.exp(-0.5 * ((wave - w0) / sigma) ** 2)

    flux = 1.0 + 0.25 * np.exp(-((wave - 5200.0) ** 2) / 3e6) + rng.normal(0.0, 0.06, wave.size)
    for w0, amp in ((6563.0, 2.6), (6583.0, 0.9), (6548.0, 0.3), (5007.0, 1.6), (4959.0, 0.55), (4861.0, 0.9)):
        flux += line(w0, amp)
    with pm.make_plot("inset", figsize=(9, 5.5), formats=FORMATS) as (fig, ax):
        ax.plot(wave, flux, lw=0.8)
        ax.set_xlabel(r"$\lambda_{\rm rest}$ [$\mathrm{\AA}$]")
        ax.set_ylabel(r"$F_\lambda$ [arb.]")
        ax.set_ylim(0.6, 4.6)
        ax.annotate(
            r"[O III] $\lambda 5007$",
            xy=(5007.0, 2.75),
            xytext=(5450.0, 3.9),
            ha="right",
            arrowprops={"arrowstyle": "->"},
        )
        ax.annotate(r"H$\beta$", xy=(4861.0, 2.05), xytext=(4350.0, 3.0), arrowprops={"arrowstyle": "->"})
        axins = ax.inset_axes([0.62, 0.5, 0.35, 0.45])
        axins.plot(wave, flux, lw=1.0)
        axins.set_xlim(6520.0, 6610.0)
        axins.set_ylim(0.7, 3.9)
        axins.tick_params(labelsize=11)
        axins.grid(False)
        ax.indicate_inset_zoom(axins)


def fig_secondary(pm: PlotManager) -> None:
    from astropy.cosmology import Planck18

    z_grid = np.linspace(0.0, 10.0, 2000)
    t_grid = Planck18.lookback_time(z_grid).value

    def z_to_t(z: np.ndarray) -> np.ndarray:
        return np.interp(z, z_grid, t_grid)

    def t_to_z(t: np.ndarray) -> np.ndarray:
        return np.interp(t, t_grid, z_grid)

    z = np.linspace(0.0, 8.0, 400)
    sfrd = 0.015 * (1.0 + z) ** 2.7 / (1.0 + ((1.0 + z) / 2.9) ** 5.6)  # Madau & Dickinson 2014
    with pm.make_plot("secondary", figsize=(8, 5.5), formats=FORMATS) as (fig, ax):
        ax.plot(z, sfrd)
        ax.set_yscale("log")
        ax.set_xlim(0.0, 8.0)
        ax.set_xlabel(r"$z$")
        ax.set_ylabel(r"$\psi\ [M_\odot\,{\rm yr}^{-1}\,{\rm Mpc}^{-3}]$")
        ax.tick_params(which="both", top=False)
        sec = ax.secondary_xaxis("top", functions=(z_to_t, t_to_z))
        sec.set_xticks([4, 8, 10, 12, 13])
        sec.minorticks_off()
        sec.set_xlabel("lookback time [Gyr]")


def credible_levels(hist: np.ndarray, masses: tuple = (0.95, 0.68)) -> list:
    flat = np.sort(hist.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    return [flat[np.searchsorted(cum, m)] for m in masses]


def fig_corner(pm: PlotManager, rng: np.random.Generator) -> None:
    labels = (r"$\Omega_{\rm m}$", r"$S_8$")
    chains = {
        "chain A": rng.multivariate_normal(
            [0.30, 0.78], [[0.03**2, -0.6 * 0.03 * 0.02], [-0.6 * 0.03 * 0.02, 0.02**2]], 60_000
        ),
        "chain B": rng.multivariate_normal(
            [0.32, 0.80], [[0.04**2, -0.4 * 0.04 * 0.015], [-0.4 * 0.04 * 0.015, 0.015**2]], 60_000
        ),
    }
    extent = ((0.17, 0.47), (0.71, 0.86))
    with pm.make_plot("corner", custom_layout=True, figsize=(7.5, 7.5), tight_layout=False, formats=FORMATS) as fig:
        gs = fig.add_gridspec(2, 2, hspace=0.05, wspace=0.05)
        ax_x = fig.add_subplot(gs[0, 0])
        ax_2d = fig.add_subplot(gs[1, 0], sharex=ax_x)
        ax_y = fig.add_subplot(gs[1, 1], sharey=ax_2d)
        ax_leg = fig.add_subplot(gs[0, 1])
        handles = []
        for i, (name, samples) in enumerate(chains.items()):
            color = f"C{i}"
            ax_x.hist(samples[:, 0], bins=60, range=extent[0], density=True, histtype="step", color=color, lw=1.5)
            ax_y.hist(
                samples[:, 1],
                bins=60,
                range=extent[1],
                density=True,
                histtype="step",
                color=color,
                lw=1.5,
                orientation="horizontal",
            )
            hist, xe, ye = np.histogram2d(samples[:, 0], samples[:, 1], bins=60, range=extent)
            hist = gaussian_filter(hist, 1.0)
            xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
            levels = credible_levels(hist)
            ax_2d.contourf(
                xc, yc, hist.T, levels=[*levels, hist.max()], colors=[to_rgba(color, 0.25), to_rgba(color, 0.55)]
            )
            ax_2d.contour(xc, yc, hist.T, levels=levels, colors=color, linewidths=1.2)
            handles.append(plt.Line2D([], [], color=color, lw=2, label=name))
        ax_2d.set_xlabel(labels[0])
        ax_2d.set_ylabel(labels[1])
        ax_x.tick_params(labelbottom=False)
        ax_x.set_yticks([])
        ax_y.tick_params(labelleft=False)
        ax_y.set_xticks([])
        ax_leg.axis("off")
        ax_leg.legend(handles=handles, loc="center")


def fig_labels(pm: PlotManager, rng: np.random.Generator) -> None:
    with pm.make_plot("labels", nrows=2, ncols=2, figsize=(11, 8.5), formats=FORMATS) as (fig, axes):
        ax_a, ax_b, ax_c, ax_d = axes.flat

        x = np.linspace(-50.0, 50.0, 400)
        ax_a.plot(x, x**3 / 1e3)
        ax_a.set_yscale("symlog", linthresh=1.0)
        ax_a.axhline(0.0, color="0.5", lw=0.8, ls=":")
        ax_a.annotate(r"linear for $|y| < 1$", xy=(5.0, 0.12), xytext=(8.0, -40.0), arrowprops={"arrowstyle": "->"})
        ax_a.set_xlabel(r"$x$")
        ax_a.set_ylabel(r"$x^3 / 10^3$")

        groups = [rng.normal(m, s, 300) for m, s in ((0.0, 1.0), (1.0, 0.7), (0.5, 1.4))]
        ax_b.boxplot(groups, tick_labels=["A", "B", "C"])
        ax_b.set_ylim(-5.5, 7.0)
        ax_b.set_ylabel(r"$\Delta m$ [mag]")

        t = np.linspace(0.0, 1.0, 100)
        for alpha in (0.5, 1.0, 1.5, 2.0):
            ax_c.plot(t, t**alpha, label=rf"$\alpha = {alpha}$")
        ax_c.set_ylim(-0.4, 1.6)
        ax_c.legend(title=r"$f \propto t^{\alpha}$", ncol=2, loc="upper left")
        ax_c.set_xlabel(r"$t / t_{\rm H}$")
        ax_c.set_ylabel(r"$\frac{{\rm d}N}{{\rm d}z}\ [{\rm deg}^{-2}]$")

        y = np.linspace(0.0, 3.0, 200)
        ax_d.fill_betweenx(y, 0.8 * np.exp(-y), 1.2 * np.exp(-y), alpha=0.3, lw=0)
        ax_d.plot(np.exp(-y), y)
        ax_d.text(
            0.95,
            0.95,
            "N = 12,345, S/N > 5\nZ_BEST < 2 | {spec}\nz ≥ 2, 5 μm, 4000 Å",
            transform=ax_d.transAxes,
            ha="right",
            va="top",
            bbox={"boxstyle": "round", "facecolor": "none", "edgecolor": "0.6"},
        )
        ax_d.set_xlabel(r"$e^{-z}$")
        ax_d.set_ylabel(r"$z$")

        for ax, position, label in zip(axes.flat, ("upper left", "upper right", "lower left", "lower right"), "abcd"):
            add_subplot_labels(np.array([ax]), labels=[f"({label})"], position=position)


def fig_panels(pm: PlotManager, rng: np.random.Generator) -> None:
    a, b = rng.normal(0.0, 1.0, 5000), rng.normal(0.8, 1.3, 5000)
    bins = np.linspace(-5.0, 6.0, 45)
    with pm.make_plot("panels", nrows=2, ncols=2, figsize=(11, 8.5), add_labels=True, formats=FORMATS) as (
        fig,
        axes,
    ):
        ax = axes[0, 0]
        ax.hist(a, bins, alpha=0.6, label="sample A")
        ax.hist(b, bins, histtype="step", hatch="///", lw=1.5, label="sample B")
        ax.set_xlabel(r"$\Delta z / (1+z)$")
        ax.set_ylabel("N")
        ax.legend(loc="upper right")

        ax = axes[0, 1]
        ax.scatter(a[:400], 0.6 * a[:400] + rng.normal(0, 0.5, 400), s=12, label="sample A")
        ax.scatter(b[:400], -0.4 * b[:400] + rng.normal(0, 0.5, 400), s=12, marker="s", label="sample B")
        ax.set_xlabel(r"$g - r$")
        ax.set_ylabel(r"$r - i$")
        ax.legend(loc="lower right")

        ax = axes[1, 0]
        for x, lab in ((a, "sample A"), (b, "sample B")):
            ax.step(np.sort(x), np.linspace(0.0, 1.0, x.size), where="post", label=lab)
        ax.set_xlabel(r"$\Delta z / (1+z)$")
        ax.set_ylabel("CDF")
        ax.legend(loc="lower right")

        ax = axes[1, 1]
        ax.bar(["GOLD", "SILVER", "BRONZE", "LOW"], [0.42, 0.31, 0.18, 0.09], color=["C0", "C1", "C2", "C3"])
        ax.set_ylim(0.0, 0.5)
        ax.set_ylabel("fraction")


def fig_density(pm: PlotManager, rng: np.random.Generator) -> None:
    z_spec = rng.gamma(3.0, 0.35, 60_000)
    z_phot = z_spec + 0.03 * (1.0 + z_spec) * rng.standard_normal(z_spec.size)
    bad = rng.random(z_spec.size) < 0.04
    z_phot[bad] = rng.uniform(0.0, 4.0, bad.sum())
    yy, xx = np.mgrid[-3:3:200j, -3:3:200j]
    field = np.exp(-(xx**2 + yy**2) / 2.0) * (1.0 + 0.3 * np.cos(3.0 * xx) * np.sin(2.0 * yy))
    with pm.make_plot("density", ncols=2, figsize=(13, 5.5), formats=FORMATS) as (fig, axes):
        hb = axes[0].hexbin(z_spec, z_phot, gridsize=60, extent=(0, 4, 0, 4), norm=LogNorm(), mincnt=1)
        axes[0].plot([0, 4], [0, 4], color="k", lw=0.8)
        axes[0].set_xlabel(r"$z_{\rm spec}$")
        axes[0].set_ylabel(r"$z_{\rm phot}$")
        axes[0].set_aspect("equal")
        fig.colorbar(hb, ax=axes[0], label="N per hexagon")
        im = axes[1].imshow(field, origin="lower", extent=(-3, 3, -3, 3))
        axes[1].set_xlabel(r"$x$ [deg]")
        axes[1].set_ylabel(r"$y$ [deg]")
        fig.colorbar(im, ax=axes[1], label=r"$\kappa$")


def palette(dark: bool) -> list:
    plot_settings(dark=dark)
    return [to_hex(c) for c in plt.rcParams["axes.prop_cycle"].by_key()["color"]]


def write_page(sections: dict) -> Path:
    blocks = []
    for title, names in sections.items():
        blocks.append(f"<h2>{title}</h2>")
        for name in names:
            if not (OUT / "light" / f"{name}.png").exists():
                continue
            cells = "".join(
                f'<figure class="{mode}"><a href="{mode}/{name}.pdf"><img src="{mode}/{name}.png" alt="{name}, '
                f'{mode}" loading="lazy"></a><figcaption>{mode} &middot; <a href="{mode}/{name}.pdf">pdf</a>'
                "</figcaption></figure>"
                for mode in ("light", "dark")
            )
            blocks.append(f'<section><h3>{name}</h3><p>{CAPTIONS[name]}</p><div class="pair">{cells}</div></section>')
    swatches = "".join(
        f'<div class="swatches {mode}"><span class="mode">{mode}</span>'
        + "".join(
            f'<span class="sw"><i style="background:{c}"></i>C{i} {c}</span>'
            for i, c in enumerate(palette(mode == "dark"))
        )
        + "</div>"
        for mode in ("light", "dark")
    )
    plt.rcdefaults()
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>coruscant styles</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; margin: 0 auto; max-width: 1500px; padding: 16px 24px;
         background: #f9f9f7; color: #0b0b0b; }}
  h1 {{ margin-bottom: 4px; }} h2 {{ margin: 36px 0 0; border-bottom: 1px solid #c3c2b7; }}
  h3 {{ margin: 22px 0 2px; font-size: 1.1em; }}
  p {{ margin: 4px 0 10px; color: #52514e; max-width: 1100px; }}
  code {{ background: #ecebe6; padding: 1px 4px; border-radius: 3px; font-size: 0.9em; }}
  pre {{ background: #ecebe6; padding: 10px 14px; border-radius: 6px; overflow-x: auto; }}
  .toggle button {{ font: inherit; padding: 4px 12px; margin-right: 4px; border: 1px solid #c3c2b7;
                    background: #fff; border-radius: 4px; cursor: pointer; }}
  .toggle button.on {{ background: #0b0b0b; color: #f9f9f7; }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  body.only-light .pair, body.only-dark .pair {{ grid-template-columns: 1fr; max-width: 1000px; }}
  body.only-light figure.dark, body.only-dark figure.light {{ display: none; }}
  figure {{ margin: 0; padding: 10px; border-radius: 6px; }}
  figure.light {{ background: #ffffff; border: 1px solid #e1e0d9; }}
  figure.dark {{ background: #1a1a19; color: #c3c2b7; }}
  figure.dark a {{ color: #86b6ef; }}
  img {{ width: 100%; height: auto; display: block; }}
  figcaption {{ font-size: 0.85em; margin-top: 4px; }}
  .swatches {{ display: flex; flex-wrap: wrap; gap: 6px 14px; padding: 8px 12px; border-radius: 6px; margin: 6px 0;
               font-family: ui-monospace, monospace; font-size: 0.85em; align-items: center; }}
  .swatches.light {{ background: #fff; border: 1px solid #e1e0d9; }} .swatches.dark {{ background: #1a1a19; color: #f0efec; }}
  .swatches .mode {{ width: 3em; font-weight: bold; }}
  .sw i {{ display: inline-block; width: 22px; height: 12px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }}
  @media (max-width: 900px) {{ .pair {{ grid-template-columns: 1fr; }} }}
</style></head><body>
<h1>coruscant figure styles</h1>
<p>Every figure is made by <code>coruscant/scripts/style_gallery.py</code> through <code>PlotManager</code>,
with <code>dark=False</code> (left) and <code>dark=True</code> (right). Styles: <code>coruscant/plots/styles/light.mplstyle</code>
and the colour layer <code>dark.mplstyle</code>. Click a figure for its PDF.</p>
<pre>from coruscant.plots import PlotManager, style_paths

pm = PlotManager(root="figures/", overwrite=True)             # light (default)
pm = PlotManager(root="figures/dark/", dark=True)             # dark
with pm.make_plot("name", figsize=(8, 5.5), formats=["pdf", "png"]) as (fig, ax):
    ...
plt.style.use(style_paths(dark=False))                        # without a manager</pre>
<p>Colour cycle (every pair distinct for normal and colour-blind vision). Text font: Coruscant CM Serif
(Computer Modern Unicode bundled with coruscant), mathtext in Computer Modern.</p>
{swatches}
<div class="toggle"><button data-mode="both" class="on">both</button><button data-mode="light">light</button><button data-mode="dark">dark</button></div>
{''.join(blocks)}
<script>
  document.querySelectorAll(".toggle button").forEach(b => b.addEventListener("click", () => {{
    document.querySelectorAll(".toggle button").forEach(o => o.classList.toggle("on", o === b));
    document.body.className = b.dataset.mode === "both" ? "" : "only-" + b.dataset.mode;
  }}));
</script>
</body></html>
"""
    path = OUT / "index.html"
    path.write_text(html)
    return path


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description="coruscant style gallery")
    parser.add_argument("--out", type=Path, default=OUT, help="output directory (default docs/style)")
    OUT = parser.parse_args().out
    usetex_ok, reason = verify_usetex()
    for dark in (False, True):
        root = str(OUT / ("dark" if dark else "light"))
        rng = np.random.default_rng(42)
        pm = PlotManager(root=root, default_dpi=DPI, overwrite=True, dark=dark)
        fig_baseline(pm, rng)
        fig_cycle(pm)
        fig_errorbars(pm, np.random.default_rng(7))
        fig_loglog(pm)
        fig_ratio(pm, rng)
        fig_inset(pm, rng)
        fig_secondary(pm)
        fig_corner(pm, rng)
        fig_labels(pm, rng)
        fig_panels(pm, rng)
        fig_density(pm, rng)
        if usetex_ok:
            pm_tex = PlotManager(
                root=root, default_dpi=DPI, overwrite=True, dark=dark, custom_settings={"text.usetex": True}
            )
            fig_errorbars(pm_tex, np.random.default_rng(7), name="usetex")
        else:
            print(f"usetex figure skipped: {reason}")
    plt.close("all")
    print(write_page(SECTIONS))


if __name__ == "__main__":
    main()
