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

