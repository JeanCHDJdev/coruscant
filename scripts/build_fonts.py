"""
Build coruscant/plots/fonts/ from the Computer Modern Unicode (cm-unicode 0.7.0) OTF fonts of texlive.

cmr10 (matplotlib's Computer Modern) uses TeX's OT1 layout: "<" ">" "_" "|" "{" "}" "\\" '"' draw as
other glyphs in plain text. CMU Serif has the same design with a Unicode cmap. Its CFF outlines are
converted to TrueType (matplotlib embeds any Type 42 font as /FontFile2, a TrueType-only slot) and
the family is renamed, as the OFL requires for a modified version (Reserved Font Family Name
"Computer Modern Unicode fonts").

Usage (Perlmutter): pixi run python scripts/build_fonts.py
"""

import argparse
import shutil
from pathlib import Path

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

TEXLIVE = Path("/global/common/software/nersc9/texlive/2024/texmf-dist")
SRC_DIR = TEXLIVE / "fonts/opentype/public/cm-unicode"
DOC_DIR = TEXLIVE / "doc/fonts/cm-unicode"
OUT_DIR = Path(__file__).resolve().parents[1] / "coruscant/plots/fonts"

FAMILY = "Coruscant CM Serif"
# source file -> (style name, OS/2 weight class)
FACES = {
    "cmunrm": ("Regular", 400),
    "cmunti": ("Italic", 400),
    "cmunbx": ("Bold", 700),
    "cmunbi": ("Bold Italic", 700),
}
MAX_ERR = 1.0  # cubic -> quadratic tolerance, font units (1000 per em)


def otf_to_ttf(src: Path, dst: Path, style: str, weight: int) -> None:
    """Convert one CFF-flavoured OTF to TrueType outlines and rename it to FAMILY."""
    font = TTFont(src)
    glyph_set = font.getGlyphSet()
    order = font.getGlyphOrder()

    glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = {}
    for name in order:
        pen = TTGlyphPen(glyph_set)
        # CFF contours run counter-clockwise, TrueType clockwise
        glyph_set[name].draw(Cu2QuPen(pen, max_err=MAX_ERR, reverse_direction=True))
        glyf[name] = pen.glyph()
    font["glyf"] = glyf
    font["loca"] = newTable("loca")
    for tag in ("CFF ", "VORG", "TeX "):  # "TeX " = TeX-engine metrics, unknown to the fontTools subsetter
        if tag in font:
            del font[tag]

    maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for attr in (
        "maxTwilightPoints",
        "maxStorage",
        "maxFunctionDefs",
        "maxInstructionDefs",
        "maxStackElements",
        "maxSizeOfInstructions",
        "maxComponentElements",
    ):
        setattr(maxp, attr, 0)
    maxp.maxZones = 1
    font["maxp"] = maxp

    font["head"].glyphDataFormat = 0
    font["post"].formatType = 2.0
    font["post"].extraNames = []
    font["post"].mapping = {}
    font["OS/2"].usWeightClass = weight
    font.sfntVersion = "\x00\x01\x00\x00"

    # names only; copyright (0) and licence (13, 14) records are kept
    postscript = f"{FAMILY.replace(' ', '')}-{style.replace(' ', '')}"
    for record in font["name"].names:
        if record.nameID in (1, 16):
            record.string = FAMILY
        elif record.nameID in (2, 17):
            record.string = style
        elif record.nameID == 4:
            record.string = f"{FAMILY} {style}"
        elif record.nameID in (3, 6):
            record.string = postscript
    font.save(dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for src, (style, weight) in FACES.items():
        dst = args.out / f"coruscant-cm-serif-{style.lower().replace(' ', '-')}.ttf"
        otf_to_ttf(SRC_DIR / f"{src}.otf", dst, style, weight)
        print(f"{SRC_DIR / (src + '.otf')} -> {dst}")
    shutil.copyfile(DOC_DIR / "OFL.txt", args.out / "OFL.txt")


if __name__ == "__main__":
    main()
