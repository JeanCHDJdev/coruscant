# coruscant 
---------------------------------------------------------

"There are people from a thousand worlds on Coruscant. Worlds that have faced similar struggles. You may see it as a city of metal, but there is wisdom to be found here. And allies." - *Qui-Gon Jinn*

### A toolkit package for astronomical and cosmological analysis

-----------------------------------------------------------------

Coruscant, the world city, the ecumenopolis, capital of the Old Republic. And also my personal place to store code I find useful for cosmological pipelines, analysis, papers, plots, and more. To be built as I go !


### Installation: 
------------------

Coruscant uses `pixi` for environment management and editable installation.
To create the environment and register the default Jupyter kernel, run
```bash
pixi install
pixi run setup
```

To enter the environment interactively, run
```bash
pixi shell
```

`pixi run setup` performs `pip install -e .` and registers the default kernel (`coruscant`).
For manual kernel registration, use:
```bash
pixi run python -m ipykernel install --user --name coruscant --display-name "coruscant"
```

### Figures:
------------
`PlotManager` applies the coruscant style (`coruscant/plots/styles/light.mplstyle`); `dark=True` adds the dark colour
layer (`dark.mplstyle`). Without a manager: `plt.style.use(style_paths(dark=False))`.
Text font: "Coruscant CM Serif" (Computer Modern Unicode, bundled in `coruscant/plots/fonts`, registered on import,
rebuilt by `scripts/build_fonts.py`), so `<`, `>`, `_`, `|`, `{}` work in plain-text labels. Every pair of the 8 cycle
colours is distinct for normal and colour-blind vision (`coruscant.plots.palette`, checked in the tests).

```python
from coruscant.plots import PlotManager

pm = PlotManager(root="figures/", overwrite=True)  # dark=True for dark slides
with pm.make_plot("name", figsize=(8, 5.5), formats=["pdf", "png"]) as (fig, ax):
    ax.plot(x, y)
```

Example gallery (light vs dark, insets, ratio panels, corner plots, panel labels, usetex):
`pixi run python scripts/style_gallery.py` -> `docs/style/index.html`

### Pages:
-----------
`coruscant.pages` builds HTML results pages in one look that matches the figures: Coruscant CM Serif text (web
subsets of the bundled font), the figure colour cycle and sizes (read from `light.mplstyle`), LaTeX through MathJax,
interactive plots through Plotly. Stdlib only at import.

```python
from coruscant import pages as cp

site = cp.Site(root="pages/", stop=WORKSPACE.parent, page_defaults=dict(brand="My pages", macros={"Msun": r"M_\odot"}))
rel = "results/index.html"
body = (cp.lede("What is measured, on which data and version.")
        + cp.metrics([(r"$\sigma_{\rm NMAD}$", r"$1.4826\,\mathrm{median}|\delta z - \mathrm{median}\,\delta z|$")])
        + cp.stats([(r"$\sigma_{\rm NMAD}$", cp.fmt(nmad, 4), f"N = {cp.fmt(n)}")])
        + cp.figure(site.src("/abs/path/fig.png", rel), "Caption with the detail.")
        + cp.tabs("sample", [("fiducial", cp.table(df)), ("variant", cp.table(df2))])
        + cp.details("Method", cp.eq(r"\delta z = (z_p - z_s)/(1 + z_s)"))
        + cp.caveats(["One line each."]))
site.publish(rel, site.page(rel, "Title", body, stamp=cp.stamp("make_page.py", ["summary.csv"], "v6")))
```

- `coruscant/pages/tools/`: `theme` (palette, fonts, MathJax, Plotly), `components` (lede, metrics, stats, figure,
  grid, table, tabs, details, cards, callout, badge, eq, code, caveats, stamp), `layout` (page shell), `publish`
  (`Site`: refuses missing or owner-only resources, `?v=mtime` cache busting, mode 0640; private pages:
  `make_private_dir` + `write_private`, self-contained, mode 0600), `links` (`check_links`), `explorers` (knobs
  with Python twins, Plotly helpers), `diagrams` (`flow` block diagrams), `mdtext` (markdown with LaTeX), `browser`
  (headless check). `templates/` holds the HTML skeletons, `static/` the stylesheet and script inlined in every page.
- Fonts: `Site` installs four WOFF2 subsets (about 40 kB each) once into `<root>/assets/fonts` and links them;
  `fonts="embed"` inlines them for self-contained pages.
- Browser check (needs node + playwright in the env and a Chromium build):
  `PLAYWRIGHT_BROWSERS_PATH=$SCRATCH/.cache/ms-playwright playwright install --only-shell chromium`, then
  `coruscant.pages.tools.browser.check(page, out_prefix)` returns console errors, MathJax / Plotly / font status,
  explorer consistency lines, tab switching, table sorting, figure zoom, diagram details, anchors into folds and
  overflow at 420 px, with screenshots (an owner-only page needs an owner-only screenshot directory).
- Example page with every component: `pixi run python scripts/pages_gallery.py` -> `docs/pages/index.html`.

### Format:
-----------
Coruscant provides Black-based formatting tasks.

To format the repository, run
```bash
pixi run format
```

To check formatting without modifying files, run
```bash
pixi run format-check
```

### Tests:
----------
`coruscant` runs its test suite with `pytest`.

To run the tests, use
```bash
pixi run test
```

Common commands:

```bash
pixi run setup
pixi run reset-lock
pixi run test
pixi run format
pixi run format-check
pixi shell
```

