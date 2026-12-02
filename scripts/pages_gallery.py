"""Example results page built with coruscant.pages on synthetic data: every component in use, as a template.

    pixi run python scripts/pages_gallery.py [--out DIR]   ->  DIR/index.html (linked fonts), DIR/standalone.html
                                                              (self-contained), DIR/figures/, DIR/tables/
                                                              (default DIR = docs/pages)

The numbers on the page are read back from the table the script writes first (tables/summary.csv), as results pages
must; the explorers' default states are checked against the same table.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import coruscant.pages as cp  # noqa: E402
from coruscant.pages.tools import explorers as ex  # noqa: E402
from coruscant.plots import PlotManager  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "pages"
MACROS = {"zp": r"z_{\rm phot}", "zs": r"z_{\rm spec}", "nmad": r"\sigma_{\rm NMAD}"}


def mock(seed: int = 1, n: int = 6000) -> pd.DataFrame:
    """Synthetic photo-z catalogue: spec-z, magnitude, photo-z with magnitude-dependent scatter and 3-6 % outliers."""
    rng = np.random.default_rng(seed)
    zs = rng.gamma(2.2, 0.35, n)
    mag = rng.uniform(19.0, 25.0, n)
    sig = 0.012 + 0.004 * (mag - 19.0)
    zp = zs + rng.normal(0, 1, n) * sig * (1 + zs)
    out = rng.uniform(0, 1, n) < 0.02 + 0.008 * (mag - 19.0)
    zp[out] = rng.uniform(0, 4, out.sum())
    snr = 10 ** (0.4 * (26.0 - mag)) / 3
    p_good = 1 / (1 + np.exp((np.abs(zp - zs) / (1 + zs) - 0.05) / 0.02 + rng.normal(0, 1.0, n)))
    return pd.DataFrame({"zs": zs, "zp": zp, "mag": mag, "snr": snr, "p_good": p_good})


def dz(df):
    return (df.zp - df.zs) / (1 + df.zs)


def metrics_of(d: pd.Series) -> dict:
    """NMAD, bias (median) and outlier fraction of dz = (zp - zs) / (1 + zs)."""
    med = float(np.median(d))
    return {
        "n": int(len(d)),
        "nmad": float(1.4826 * np.median(np.abs(d - med))),
        "bias": med,
        "eta": float(np.mean(np.abs(d) > 0.15)),
    }


def write_tables(df: pd.DataFrame, tables: Path) -> Path:
    rows = []
    for name, sel in (("all", df.mag < 99), ("bright", df.mag < 22.5), ("faint", df.mag >= 22.5)):
        rows.append({"sample": name, **metrics_of(dz(df[sel]))})
    for lo in np.arange(19.0, 25.0, 1.0):
        sel = (df.mag >= lo) & (df.mag < lo + 1)
        rows.append({"sample": f"{lo:.0f} ≤ m < {lo + 1:.0f}", **metrics_of(dz(df[sel]))})
    tables.mkdir(parents=True, exist_ok=True)
    out = tables / "summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def figures(df: pd.DataFrame, root: Path) -> dict[str, Path]:
    pm = PlotManager(root=str(root), overwrite=True, default_figsize=(7.5, 6.2), default_dpi=150)
    out = {}
    with pm.make_plot("zphot_zspec", formats=["png"]) as (fig, ax):
        hb = ax.hexbin(df.zs, df.zp, gridsize=70, mincnt=1, bins="log", extent=(0, 4, 0, 4), cmap="plasma")
        z = np.linspace(0, 4, 50)
        ax.plot(z, z, color="k", lw=1)
        for s in (-1, 1):
            ax.plot(z, z + s * 0.15 * (1 + z), color="k", lw=1, ls="--")
        ax.set(xlabel=r"$z_{\rm spec}$", ylabel=r"$z_{\rm phot}$", xlim=(0, 4), ylim=(0, 4))
        fig.colorbar(hb, ax=ax, label="mock: objects per cell")
    out["scatter"] = root / "zphot_zspec.png"
    with pm.make_plot("dz_hist", formats=["png"]) as (fig, ax):
        for i, (name, sel) in enumerate((("bright", df.mag < 22.5), ("faint", df.mag >= 22.5))):
            ax.hist(dz(df[sel]), bins=np.linspace(-0.3, 0.3, 121), histtype="step", lw=1.8, label=name, density=True)
        ax.set(xlabel=r"$\delta z$", ylabel="density", xlim=(-0.3, 0.3))
        ax.legend()
    out["hist"] = root / "dz_hist.png"
    return out


def body(site_src, df: pd.DataFrame, summary: pd.DataFrame, figs: dict, table_name: str) -> str:
    s = summary.set_index("sample")
    a, b, f = s.loc["all"], s.loc["bright"], s.loc["faint"]
    stats = cp.stats(
        [
            (r"$\nmad$", cp.fmt(a.nmad, 4), f"N = {cp.fmt(int(a.n))}"),
            (r"$\eta$ ($|\delta z| > 0.15$)", f"{100 * a.eta:.1f} %", "all magnitudes"),
            ("bias", f"{a.bias:+.4f}", r"median $\delta z$"),
            (r"$\nmad$ faint", cp.fmt(f.nmad, 4), r"$m \geq 22.5$, " + f"N = {cp.fmt(int(f.n))}"),
        ]
    )
    metrics = cp.metrics(
        [
            (r"$\delta z$", r"$(\zp - \zs)/(1 + \zs)$", "scaled residual"),
            (
                r"$\nmad$",
                r"$1.4826\,\mathrm{median}\,|\delta z - \mathrm{median}\,\delta z|$",
                "normalised median absolute deviation",
            ),
            (r"$\eta$", r"$N(|\delta z| > 0.15)/N$", "outlier fraction"),
        ],
        title="Metrics",
    )
    key = (
        "<ul>"
        f"<li>Bright ($m < 22.5$): $\\nmad$ = {b.nmad:.4f}, $\\eta$ = {100 * b.eta:.1f} %"
        f" (N = {cp.fmt(int(b.n))}).</li>"
        f"<li>Faint ($m \\geq 22.5$): $\\nmad$ = {f.nmad:.4f}, $\\eta$ = {100 * f.eta:.1f} %"
        f" (N = {cp.fmt(int(f.n))}).</li>"
        "</ul>"
    )
    main_figs = cp.grid(
        cp.figure(
            site_src(figs["scatter"]),
            r"Photo-z against spec-z (mock). Dashed: $|\delta z| = 0.15$; colour: objects per hexagon (log).",
        ),
        cp.figure(site_src(figs["hist"]), r"$\delta z$ of the bright and faint halves, normalised; 0.005 bins."),
    )
    bins = summary[summary["sample"].str.contains("≤")].rename(
        columns={"sample": "magnitude bin", "n": "N", "nmad": "NMAD", "bias": "bias", "eta": "η"}
    )
    named = summary.rename(columns={"n": "N", "nmad": "NMAD", "eta": "η"})
    variants = cp.tabs(
        "sample",
        [
            ("all", cp.table(named.iloc[:1], digits=4)),
            (
                "bright",
                cp.table(named.iloc[1:2], digits=4) + cp.callout("Bright half: the fiducial training range.", "info"),
            ),
            (
                "faint",
                cp.table(named.iloc[2:3], digits=4)
                + cp.callout("Faint half: extrapolation, read with care.", "caution"),
            ),
        ],
        label="sample",
    )

    # explorers, default states read from the summary table
    emb = ex.embed({"p": df.p_good.values, "bright": (df.mag < 22.5).values, "hi_snr": (df.snr > 30).values}, {"p": 3})
    p = np.array([np.nan if v is None else v for v in emb["p"]])
    exp_t = ex.threshold_summary(
        {"p": emb["p"], "subsets": {}, "flags": {}}, {"subset": "all", "t": 0.5, "require": []}
    )
    thr = ex.threshold_block(
        "thr",
        {
            "subsets": [("all", "all"), ("bright", "bright half")],
            "flags": [{"key": "hi_snr", "label": "S/N > 30"}],
            "default": {"subset": "all", "t": 0.5, "require": []},
            "labels": {"above": "objects", "sum": "expected count"},
            "xlabel": "P(good)",
            "expected": {"n_den": len(p), "n_above": int(np.sum(p > 0.5)), "sum_p": exp_t["sum_p"]},
            "tol": 1e-6,
            "source": "the mock catalogue",
            "t_label": "threshold $t$",
        },
        {"p": emb["p"], "subsets": {"bright": emb["bright"]}, "flags": {"hi_snr": emb["hi_snr"]}},
        "the mock catalogue",
    )
    dist_data = {
        k: ex.embed({"v": dz(df[sel]).values, "snr": df.snr[sel].values}, {"v": 5, "snr": 2})
        for k, sel in (("bright", df.mag < 22.5), ("faint", df.mag >= 22.5))
    }
    quantities = []
    for k in ("bright", "faint"):
        twin = ex.distribution_summary(dist_data, {"key": k, "snr_min": 0.0})
        quantities.append(
            {
                "key": k,
                "option": k,
                "label": "δz",
                "d": 4,
                "range": [-0.2, 0.2],
                "bin": 0.004,
                "ref": 0.0,
                "cite": "zero bias",
                "snr_default": 0.0,
                "expected": twin,
                "source": "the embedded mock",
            }
        )
    dist = ex.distribution_block(
        "dist",
        {
            "quantities": quantities,
            "default": {"key": "bright"},
            "snr_label": "S/N",
            "snr_floor": 0,
            "snr_max": 200,
            "tol": 1e-6,
            "selector_label": "sample",
        },
        dist_data,
        "the mock catalogue",
    )
    rows = [
        {"sample": r["sample"], "nmad": round(r.nmad, 5), "eta": round(r.eta, 5)}
        for _, r in summary.iloc[:3].iterrows()
    ]
    sw = ex.switch_block(
        "sw",
        {
            "knobs": [{"name": "sample", "label": "sample", "options": [(r["sample"], r["sample"]) for r in rows]}],
            "default": {"sample": "all"},
            "outputs": [{"col": "nmad", "label": "NMAD", "d": 4}, {"col": "eta", "label": "η", "d": 4}],
            "expected": {"nmad": round(a.nmad, 5)},
            "tol": 1e-6,
            "source": table_name,
            "missing": "no row",
        },
        rows,
        table_name,
    )
    hist, edges = np.histogram(df.zp, bins=np.linspace(0, 4, 81))
    hist_s, _ = np.histogram(df.zs, bins=edges)
    mid = (0.5 * (edges[1:] + edges[:-1])).round(3).tolist()
    nz = ex.plotly_figure(
        "nz",
        [
            {
                "x": mid,
                "y": hist_s.tolist(),
                "type": "scatter",
                "mode": "lines",
                "name": "spec-z",
                "line": {"shape": "hvh"},
            },
            {
                "x": mid,
                "y": hist.tolist(),
                "type": "scatter",
                "mode": "lines",
                "name": "photo-z",
                "line": {"shape": "hvh", "dash": "dash"},
            },
        ],
        ex.plotly_layout("redshift", "objects per bin", height=380, showlegend=True),
        caption="Redshift distributions of the mock (hover for counts; drag to zoom).",
    )

    arch = cp.flow(
        [
            {"label": "Input", "dim": "5 bands", "detail": "$grizy$ magnitudes and errors, standardised."},
            {"label": "Linear", "dim": "10 → 256", "detail": "GELU, dropout 0.1."},
            {"label": "Linear", "dim": "256 → 256", "detail": "Two residual blocks."},
            {"label": "Softmax", "dim": "256 → 200", "detail": r"$p(z)$ on 200 bins in $0 < z < 4$."},
            {
                "label": "Loss",
                "dim": "CRPS",
                "dashed": True,
                "detail": r"$\mathrm{CRPS} = \int (F(z) - H(z - \zs))^2\,dz$, training only.",
            },
        ],
        ident="arch",
    )
    method = (
        "<p>The residual and the metrics follow the definitions above; the outlier cut is fixed at 0.15.</p>"
        + cp.eq(r"\nmad = 1.4826\;\mathrm{median}\left|\delta z - \mathrm{median}\,\delta z\right|", tag="1")
        + cp.code("summary = metrics_of(dz(df[df.mag < 22.5]))\nsummary['nmad']", "python")
    )
    return (
        cp.lede(
            "A synthetic photo-z validation, built to show every coruscant.pages component in place: key numbers, "
            "metric definitions in LaTeX, figures made with the coruscant PlotManager, variants behind buttons, "
            "interactive explorers recomputed in the browser, folds and a single caveat list."
        )
        + metrics
        + cp.section("Key results", stats + key + main_figs)
        + cp.section(
            "Variants",
            "<p>The fiducial sample is shown first; the buttons switch every block of the "
            "same group at once and the choice stays in the URL.</p>" + variants,
        )
        + cp.section(
            "Per magnitude bin",
            cp.table(bins, digits={"NMAD": 4, "bias": 4, "η": 4}, sortable=True, caption="Click a header to sort."),
        )
        + cp.section(
            "Explorers",
            "<p>Each explorer starts at the fiducial; the line under the controls checks the "
            "default state against the table the page quotes.</p>" + thr + dist + sw + nz,
        )
        + cp.section("Network", arch)
        + cp.section(
            "Details",
            cp.details("Method and equations", method, id="method")
            + cp.details(
                "Files",
                cp.kv(
                    [("table", f"<code>{table_name}</code>"), ("generator", "<code>scripts/pages_gallery.py</code>")]
                ),
            ),
        )
        + cp.caveats(
            [
                "Synthetic data: the numbers illustrate the layout and mean nothing.",
                "Outlier fraction uses a fixed 0.15 cut " + cp.badge("convention", "info") + ".",
                "Faint half extrapolates the training range " + cp.badge("preliminary", "caution") + ".",
            ]
        )
    )


def build(out: Path) -> list[Path]:
    df = mock()
    table = write_tables(df, out / "tables")
    summary = pd.read_csv(table)  # every quoted number comes from here
    figs = figures(df, out / "figures")
    site = cp.Site(
        root=out,
        page_defaults=dict(
            brand="coruscant.pages",
            macros=MACROS,
            plotly=True,
            nav=cp.navbar(
                [
                    ("index.html", "gallery"),
                    ("standalone.html", "self-contained"),
                    ("../style/index.html", "figure style"),
                ],
                current="gallery",
            ),
        ),
    )
    rel = "index.html"
    src = lambda p: site.src(p, rel)  # noqa: E731
    title = "Photo-z validation: an example page"
    common = dict(
        subtitle="Every component of coruscant.pages on a synthetic catalogue.",
        meta=[("data", "mock v1"), ("N", cp.fmt(len(df))), ("seed", "1")],
        stamp=cp.stamp("coruscant/scripts/pages_gallery.py", [os.path.relpath(table, out.parents[1])], "mock v1"),
    )
    html = site.page(rel, title, body(src, df, summary, figs, f"tables/{table.name}"), **common)
    paths = [site.publish(rel, html)]
    alone = cp.page(
        title,
        body(src, df, summary, figs, f"tables/{table.name}"),
        fonts="embed",
        macros=MACROS,
        plotly=True,
        brand="coruscant.pages",
        nav=cp.navbar([("index.html", "gallery"), ("standalone.html", "self-contained")], current="self-contained"),
        **common,
    )
    alone = cp.embed_images(alone, out, require_private=False)
    paths.append(cp.write_text(out / "standalone.html", alone, 0o640))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    for p in build(ap.parse_args().out):
        print(p)
