"""Check a built page in a headless browser (Playwright + Chromium): console and page errors, failed requests, broken
images, maths typeset (and MathJax errors), Plotly plots drawn, explorer consistency lines (a red line = the default
state does not reproduce the page's tables), web font loaded, every tab button, table sorting, figure zoom, schematic
details, an anchor opening its fold, no overflow at 420 px; screenshots. An owner-only page needs an owner-only
screenshot directory (the screenshots are written 0600).

Needs node + the playwright node module (coruscant pixi env: ``pixi add playwright``) and a Chromium build
(``PLAYWRIGHT_BROWSERS_PATH=<dir> playwright install --only-shell chromium``;
default dir $SCRATCH/.cache/ms-playwright).
MathJax and Plotly come from jsdelivr, so the check needs network access.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("browser_check.cjs")


def _env() -> dict:
    env = dict(os.environ)
    prefix = Path(sys.prefix)
    bins = [prefix / "bin"]
    env["PATH"] = os.pathsep.join([str(b) for b in bins] + [env.get("PATH", "")])
    env.setdefault("NODE_PATH", str(prefix / "lib" / "node_modules"))
    if "PLAYWRIGHT_BROWSERS_PATH" not in env and os.environ.get("SCRATCH"):
        env["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(os.environ["SCRATCH"]) / ".cache" / "ms-playwright")
    return env


def available() -> bool:
    env = _env()
    node = shutil.which("node", path=env["PATH"])
    return bool(node) and (Path(env["NODE_PATH"]) / "playwright").is_dir()


def check(page: str | os.PathLike, out_prefix: str | os.PathLike, width: int = 1400, timeout: int = 180) -> dict:
    """Run the browser check; screenshots at ``out_prefix``.png (full page) and ``out_prefix``-top.png. Returns the
    report dict, with ``problems``: the list of findings that should block sharing the page (empty when clean)."""
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    private = not Path(page).stat().st_mode & 0o077
    if private and out_prefix.parent.stat().st_mode & 0o077:
        raise PermissionError(
            f"{page} is owner-only: write its screenshots into an owner-only directory, not {out_prefix.parent}"
        )
    if not available():
        raise RuntimeError("browser check needs node and the playwright node module in this env (pixi add playwright)")
    res = subprocess.run(
        ["node", str(SCRIPT), str(page), str(out_prefix), str(width)],
        env=_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        raise RuntimeError(f"browser check failed: {res.stderr[-2000:]}")
    rep = json.loads(lines[-1])
    if "fatal" in rep:
        raise RuntimeError(f"browser check failed: {rep['fatal']}")
    if private:
        for suffix in ("", "-top", "-narrow"):
            shot = out_prefix.with_name(out_prefix.name + suffix + ".png")
            if shot.exists():
                shot.chmod(0o600)
    problems = list(rep["errors"]) + [f"broken image {s}" for s in rep["images_broken"]]
    problems += [f"explorer: {w}" for w in rep["explorer_warn"]]
    if rep["mathjax_errors"]:
        problems.append(f"{rep['mathjax_errors']} MathJax errors")
    problems += [f"tab {c['tab']} did not switch" for c in rep["clicks"] if not c["on"] or c["tab"] not in c["visible"]]
    problems += [f"tab {t} cannot be reached" for t in rep.get("tabs_skipped", [])]
    for name, res_ in rep.get("interactions", {}).items():
        problems += [f"{name}: {k} failed" for k, v in res_.items() if v is False]
    if rep.get("narrow_overflow", 0) > 2:
        problems.append(f"page {rep['narrow_overflow']} px wider than a 420 px screen")
    rep["problems"] = problems
    return rep
