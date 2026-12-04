"""Unit conversions used by the processing chain.

Every conversion reproduces the research code's arithmetic **left to right, bit
for bit**: the gal/min -> t/h chain ends with ``* 1000 / 1000`` (kg/m3 -> t/m3
under the water-density assumption) which does not cancel exactly in IEEE-754,
so it is kept.  Constants carry their sources in the docstrings.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: US gallons per cubic metre: 1 US gal = 3.785411784 L (NIST Handbook 44).
US_GALLONS_PER_M3: Final = 264.172
#: Pounds per kilogram (avdp): 1 lb = 0.45359237 kg exactly; the research code uses 2.205.
POUNDS_PER_KG: Final = 2.205
#: Water density assumed by the original flow conversions: 1 m3 of water = 1 t.
WATER_DENSITY_KG_PER_M3: Final = 1000.0
#: Specific heat of water, kJ/(t·K)  (== 4181 J/(kg·K)).
CP_WATER_KJ_PER_T_K: Final = 4181.0
#: PSI per pascal (1 psi = 6894.757293168 Pa).
PSI_PER_PA: Final = 6894.757


def f_to_c(fahrenheit: ArrayLike) -> NDArray[np.float64]:
    """Degrees Fahrenheit -> degrees Celsius: ``(F - 32) * (5 / 9)``."""
    return (np.asarray(fahrenheit, dtype=float) - 32) * (5 / 9)


def gpm_to_ton_h(gpm: ArrayLike) -> NDArray[np.float64]:
    """US gal/min -> t/h of water.

    ``(x / 264.172) * 60 * 1000 / 1000``: gal/min -> m3/min -> m3/h -> kg/h (water
    density 1000 kg/m3) -> t/h.  The trailing ``* 1000 / 1000`` is the density
    assumption written out; it is kept in this order for bit-exactness.
    """
    return (np.asarray(gpm, dtype=float) / US_GALLONS_PER_M3) * 60 * 1000 / 1000


def lbmin_to_ton_h(lb_per_min: ArrayLike) -> NDArray[np.float64]:
    """lb/min -> t/h: ``(x / 2.205) * 60 / 1000`` (kg/min -> kg/h -> t/h)."""
    return (np.asarray(lb_per_min, dtype=float) / POUNDS_PER_KG) * 60 / 1000
