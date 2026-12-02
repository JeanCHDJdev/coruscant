"""Link check of a served tree: every local src / href / CSS url() of every page resolves, and every target is readable
by the group but not by others (shared pages). Read-only."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .publish import _CSS_URL, is_local, owner_only

_ANY = re.compile(r"""\b(?:src|href)\s*=\s*(["'])(.*?)\1""", re.I | re.S)


@dataclass
class LinkReport:
    pages: int = 0
    links: int = 0
    missing: list = field(default_factory=list)  # (page, url)
    owner_only: list = field(default_factory=list)  # paths the group cannot reach
    world: list = field(default_factory=list)  # targets readable by others

    @property
    def ok(self) -> bool:
        return not (self.missing or self.owner_only or self.world)

    def summary(self, limit: int = 30) -> str:
        out = [f"{self.pages} pages, {self.links} local links"]
        for title, items in (
            ("MISSING targets", self.missing),
            ("NOT readable by the group", self.owner_only),
            ("readable OUTSIDE the group", self.world),
        ):
            if items:
                out.append(f"{title} ({len(items)}):")
                out += [f"   {x}" for x in items[:limit]]
        if self.ok:
            out.append("every local link resolves; every target is group-readable and not world-readable")
        return "\n".join(out)


def pages_under(root: Path, depth: int = 2, skip=("old", "build", "assets", "__pycache__")) -> list[Path]:
    """HTML files at most ``depth`` directories below ``root``, skipping the top-level directories in ``skip``."""
    root = Path(root)
    out = sorted(root.glob("*.html"))
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in skip):
        for level in range(depth):
            out += sorted(d.glob("/".join(["*"] * level + ["*.html"])))
    return out


def check_links(
    root: str | Path, pages: list[Path] | None = None, *, stop: Path | None = None, group: bool = True, depth: int = 2
) -> LinkReport:
    """Check the pages under ``root`` (or the given ``pages``). ``group``: also check the read policy (group-readable,
    not world-readable); ``stop``: top of the owner-only search."""
    rep = LinkReport()
    pages = pages if pages is not None else pages_under(Path(root), depth)
    rep.pages = len(pages)
    for page in pages:
        text = page.read_text(errors="replace")
        urls = [m.group(2) for m in _ANY.finditer(text)] + [m.group(2) for m in _CSS_URL.finditer(text)]
        for raw in urls:
            if not is_local(raw):
                continue
            target = (page.parent / raw.split("#")[0].split("?")[0]).resolve()
            rep.links += 1
            if not target.exists():
                rep.missing.append((str(page), raw))
                continue
            if group:
                if target.stat().st_mode & 0o004:
                    rep.world.append(str(target))
                hit = owner_only(target, stop)
                if hit:
                    rep.owner_only.append(str(hit))
    rep.world = sorted(set(rep.world))
    rep.owner_only = sorted(set(rep.owner_only))
    return rep
