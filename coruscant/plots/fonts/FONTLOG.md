# Coruscant CM Serif

Modified version of the Computer Modern Unicode fonts (cm-unicode 0.7.0, Andrey V. Panov), released
under the SIL Open Font License 1.1 (`OFL.txt`). Reserved Font Family Name of the original:
"Computer Modern Unicode fonts".

| file | source |
|---|---|
| coruscant-cm-serif-regular.ttf | cmunrm.otf (CMU Serif Roman) |
| coruscant-cm-serif-italic.ttf | cmunti.otf (CMU Serif Italic) |
| coruscant-cm-serif-bold.ttf | cmunbx.otf (CMU Serif Bold Extended) |
| coruscant-cm-serif-bold-italic.ttf | cmunbi.otf (CMU Serif Bold Extended Italic) |

Sources: texlive 2024 on NERSC Perlmutter, `texmf-dist/fonts/opentype/public/cm-unicode/`.

## Changes (2026-11-04, `scripts/build_fonts.py`)

- CFF outlines converted to TrueType (fontTools cu2qu, max error 1 unit of 1000 per em): matplotlib embeds
  every Type 42 font as `/FontFile2`, which only holds TrueType outlines.
- `TeX ` table removed (TeX-engine metrics; the fontTools subsetter cannot handle it).
- Family renamed to "Coruscant CM Serif" (name IDs 1-4, 6, 16, 17), as OFL condition 3 requires for a modified
  version; copyright and licence records unchanged.
- OS/2 weight class of regular and italic set from 500 to 400.

Used by coruscant's matplotlib style because cmr10 (matplotlib's bundled Computer Modern) has TeX's OT1 layout:
`<` `>` `_` `|` `{` `}` `\` `"` draw as other glyphs in plain text.
