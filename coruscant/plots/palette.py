"""
Colour-distance checks for categorical cycles: OKLab Delta E (x100), normal vision and simulated
protanopia / deuteranopia / tritanopia (Machado, Oliveira & Fernandes 2009, severity 1).

Floors used for the coruscant cycles (every pair, since any subset of series can share a plot):
normal vision >= 15, colour-blind >= 8.
"""

from itertools import combinations
from string import hexdigits
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from matplotlib.colors import to_rgb

NORMAL_FLOOR = 15.0
CVD_FLOOR = 8.0

CVD_MATRICES: Dict[str, np.ndarray] = {
    "protan": np.array(
        [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]
    ),
    "deutan": np.array(
        [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]
    ),
    "tritan": np.array(
        [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]
    ),
}
_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)


def _linear_rgb(color) -> np.ndarray:
    if isinstance(color, str) and len(color) == 6 and all(ch in hexdigits for ch in color):
        color = "#" + color  # bare hex, as written in .mplstyle files
    c = np.asarray(to_rgb(color))
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(color, cvd: Optional[str] = None) -> np.ndarray:
    """OKLab (L, a, b) of a colour (any matplotlib colour or bare 6-digit hex), optionally as seen with ``cvd``."""
    rgb = _linear_rgb(color)
    if cvd is not None:
        rgb = np.clip(CVD_MATRICES[cvd] @ rgb, 0.0, 1.0)
    return _LAB @ np.cbrt(_LMS @ rgb)


def delta_e(color1, color2, cvd: Optional[str] = None) -> float:
    """OKLab Delta E x100 between two colours (normal vision, or simulated ``cvd``)."""
    return float(100 * np.linalg.norm(oklab(color1, cvd) - oklab(color2, cvd)))


def min_pair_distances(colors: Iterable) -> Tuple[float, float]:
    """Smallest Delta E over all pairs: (normal vision, worst of the three colour-blind simulations)."""
    colors = list(colors)
    pairs = list(combinations(colors, 2))
    normal = min(delta_e(a, b) for a, b in pairs)
    cvd = min(delta_e(a, b, kind) for a, b in pairs for kind in CVD_MATRICES)
    return normal, cvd
