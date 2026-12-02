"""Writing pages: a :class:`Site` (a served tree whose pages reference figures in place, readable by one group) and
owner-only self-contained pages (:func:`write_private`).

Site.publish refuses a page whose local images (or other embedded resources) are missing, or owner-only (a private
figure must never be linked from a shared page), adds ``?v=<mtime>`` to image links so browsers drop stale copies, and
sets the page mode whatever the umask.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from . import layout, theme

#: embedded resources: <img src>, <script src>, <source src>, <iframe src>, <link href>, CSS url()
_TAGGED = re.compile(r"""<(img|script|source|iframe|link)\b[^>]*?\b(src|href)\s*=\s*(["'])(.*?)\3""", re.I | re.S)
_CSS_URL = re.compile(r"""url\(\s*(["']?)([^)"']+)\1\s*\)""")
_IMG = re.compile(r"""(<img\b[^>]*?\bsrc\s*=\s*)(["'])(.*?)\2""", re.I | re.S)
_REMOTE = ("http://", "https://", "//", "data:", "mailto:", "#", "javascript:", "blob:")
MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}


def is_local(url: str) -> bool:
    return bool(url) and not url.startswith(_REMOTE)


def local_refs(html: str) -> list[str]:
    """Local URLs a page loads to render (images, scripts, stylesheets, fonts): query and anchor stripped."""
    urls = [m.group(4) for m in _TAGGED.finditer(html)] + [m.group(2) for m in _CSS_URL.finditer(html)]
    return [u.split("#")[0].split("?")[0] for u in urls if is_local(u)]


def owner_only(target: Path, stop: Path | None = None) -> Path | None:
    """First path among ``target`` and its parents (up to, not including, ``stop``) that the file's group cannot read
    (the file) or traverse (a directory above it); None when the group can reach it. Paths are resolved first, so a
    symlinked or aliased tree (projectdirs vs cdirs) compares correctly."""
    target = Path(target).resolve()
    stop = Path(stop).resolve() if stop is not None else None
    for p in [target, *target.parents]:
        if stop is not None and p == stop:
            break
        mode = p.stat().st_mode
        need = 0o010 if (p != target and p.is_dir()) else 0o040
        if not mode & need:
            return p
    return None


def write_text(path: Path, text: str, mode: int) -> Path:
    """Atomic write with ``mode`` set from creation (umask and default ACLs notwithstanding)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8", closefd=False) as fh:
            fh.write(text)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    return path


@dataclass
class Site:
    """A served tree of pages.

    root: directory the pages are written under (``rel`` paths are relative to it).
    stop: top of the owner-only check (e.g. the workspace's parent); None: the directory the root and each target share.
    mode: page file mode (0o640: owner + group read, nobody else).
    fonts_dir: where the web fonts are installed once and linked from every page (default root/assets/fonts).
    group_check: refuse pages that embed owner-only resources.
    page_defaults: keyword defaults of :meth:`page` (brand, nav, macros, font, ...).
    """

    root: Path
    stop: Path | None = None
    mode: int = 0o640
    fonts_dir: Path | None = None
    group_check: bool = True
    page_defaults: dict = field(default_factory=dict)

    def __post_init__(self):
        self.root = Path(self.root).resolve()
        self.stop = Path(self.stop).resolve() if self.stop is not None else None
        self.fonts_dir = Path(self.fonts_dir).resolve() if self.fonts_dir else self.root / "assets" / "fonts"

    def _stop_for(self, target: Path) -> Path:
        """Top of the owner-only walk: ``stop``, else the deepest directory shared by the site root and the target
        (directories above it are on the page's own path, so the group reaches them if it reaches the page)."""
        return self.stop if self.stop is not None else Path(os.path.commonpath([self.root, target]))

    def path(self, rel: str) -> Path:
        return self.root / rel

    def src(self, target: str | os.PathLike, rel: str) -> str:
        """Link from the page ``rel`` to ``target`` (absolute path or relative to the root)."""
        t = Path(target)
        t = t if t.is_absolute() else self.root / t
        return os.path.relpath(t, self.path(rel).parent)

    def fonts_css(self, rel: str) -> str:
        files = theme.install_fonts(self.fonts_dir, mode=self.mode)
        return theme.font_css_links(os.path.relpath(self.fonts_dir, self.path(rel).parent), files)

    def page(self, rel: str, title: str, body: str, **kw) -> str:
        """:func:`layout.page` with the site's defaults and its installed fonts linked from the page ``rel``."""
        opts = {**self.page_defaults, **kw}
        opts.setdefault("fonts", self.fonts_css(rel))
        return layout.page(title, body, **opts)

    def publish(self, rel: str, html: str, *, cache_bust: bool = True) -> Path:
        """Write the page ``rel``; raises FileNotFoundError on a missing local resource and PermissionError on an
        owner-only one; image links get ``?v=<mtime>``."""
        out = self.path(rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        refs = sorted(set(local_refs(html)))
        missing = [u for u in refs if not (out.parent / u).exists()]
        if missing:
            raise FileNotFoundError(f"{rel} references missing files: {missing}")
        if self.group_check:
            targets = [(out.parent / u).resolve() for u in refs]
            private = sorted({str(hit) for t in targets if (hit := owner_only(t, self._stop_for(t)))})
            if private:
                raise PermissionError(f"{rel} references owner-only (private) files: {private}")
        if cache_bust:
            html = _IMG.sub(lambda m: _bust(m, out.parent), html)
        return write_text(out, html, self.mode)

    def redirect(self, rel: str, target_rel: str, title: str = "This page", note: str = "") -> Path:
        """Meta-refresh stub at ``rel`` pointing at ``target_rel``; refuses to overwrite a real page."""
        out = self.path(rel)
        if out.exists() and layout.REDIRECT_MARK not in out.read_text(errors="replace"):
            raise FileExistsError(f"{out} is a page, not a redirect stub: move it away first")
        out.parent.mkdir(parents=True, exist_ok=True)
        return write_text(out, layout.redirect(self.src(self.path(target_rel), rel), title, note), self.mode)


def _bust(m: re.Match, base: Path) -> str:
    url = m.group(3)
    if not is_local(url) or "?" in url:
        return m.group(0)
    p = base / url.split("#")[0]
    return f"{m.group(1)}{m.group(2)}{url}?v={int(p.stat().st_mtime)}{m.group(2)}" if p.exists() else m.group(0)


# ---------------------------------------------------------------------------------------------- private pages


def embed_images(html: str, base: str | os.PathLike, *, require_private: bool = True) -> str:
    """Inline every local <img> as base64 (``base``: directory the src paths are relative to). ``require_private``:
    refuse an image that its group or others can read (a private page is built from owner-only figures)."""
    base = Path(base)

    def sub(m: re.Match) -> str:
        url = m.group(3)
        if not is_local(url):
            return m.group(0)
        p = (base / url.split("?")[0].split("#")[0]).resolve()
        if require_private and p.stat().st_mode & 0o077:
            raise PermissionError(
                f"{p} is readable beyond its owner (mode {oct(p.stat().st_mode & 0o777)}): a private "
                "page embeds owner-only figures only (chmod 600, or require_private=False for public ones)"
            )
        mime = MIME.get(p.suffix.lower(), "application/octet-stream")
        return f"{m.group(1)}{m.group(2)}data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}{m.group(2)}"

    return _IMG.sub(sub, html)


def make_private_dir(path: str | os.PathLike) -> Path:
    """Owner-only directory: mode 2700 and, when setfacl exists, a default ACL that keeps new files from the group."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o2700)
    if shutil.which("setfacl"):
        subprocess.run(["setfacl", "-m", "g::---,o::---", "-d", "-m", "u::rwx,g::---,o::---", str(path)], check=True)
    return path


def write_private(
    path: str | os.PathLike, html: str, *, base: str | os.PathLike | None = None, require_private: bool = True
) -> Path:
    """Self-contained owner-only page (mode 0600 from creation) in an owner-only directory: images inlined, and no
    local resource may remain (build the page with fonts="embed"). Refuses a directory the group can enter."""
    path = Path(path)
    d = path.parent
    if not d.is_dir():
        raise FileNotFoundError(f"{d} does not exist: create it with make_private_dir() first")
    if d.stat().st_mode & 0o077:
        raise PermissionError(
            f"{d} is accessible beyond its owner (mode {oct(d.stat().st_mode & 0o7777)}): " "use make_private_dir()"
        )
    html = embed_images(html, base or d, require_private=require_private)
    left = local_refs(html)
    if left:
        raise ValueError(f"a private page must be self-contained; local references left: {left[:5]}")
    return write_text(path, html, 0o600)
