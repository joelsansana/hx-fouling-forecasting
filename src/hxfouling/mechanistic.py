"""Mechanistic pressure-drop core of the hybrid models.

A shell-and-tube exchanger with ``N`` tubes of diameter ``D0`` and length ``L``;
the process stream flows at ``M`` t/h in total; a fouling layer deposits at a
rate proportional to the throughput (coefficient ``yf``) and shrinks the tube
diameter; the friction factor follows Blasius.  The recurrence advances one
10-minute step (``1/6 h``) per row, exactly like the research code, so a
sequence of flows yields the dP path in psi and the diameter path in metres.

Units follow the original convention: flow in t/h, ``rho`` as passed by the
caller (the hybrid scripts fit it), dP returned in psi.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

TUBE_DIAMETER_M: Final = 0.01905  # design tube diameter, m
N_TUBES: Final = 900
TUBE_LENGTH_M: Final = 6.0
VISCOSITY_PA_S: Final = 1e-3
TIME_STEP_H: Final = 1 / 6  # 10 minutes
BLASIUS_COEFFICIENT: Final = 0.079
BLASIUS_EXPONENT: Final = -0.25
PSI_PER_PA: Final = 6894.757


def hx_pressure(
    flow_ton_h: ArrayLike, k: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulate the exchanger along ``flow_ton_h``; ``k = (yf, rho)``.

    Returns ``(dP_psi, D_m)``.  The loop is kept sequential on purpose: the
    diameter recurrence subtracts a term per step and a cumulative-sum rewrite
    would round differently.
    """
    total = np.asarray(flow_ton_h, dtype=float).reshape(-1)
    params = np.asarray(k, dtype=float).reshape(-1)
    if params.size < 2:
        msg = "k must provide (yf, rho)"
        raise ValueError(msg)
    yf, rho = float(params[0]), float(params[1])
    n = total.size
    diameter = np.zeros(n)
    d_p = np.zeros(n)
    for t in range(n):
        mass = total[t] / N_TUBES  # per tube, t/h
        previous = TUBE_DIAMETER_M if t == 0 else diameter[t - 1]
        diameter[t] = previous - (yf * mass * TIME_STEP_H) / (
            np.pi * rho * TUBE_LENGTH_M * TUBE_DIAMETER_M
        )
        area = (np.pi / 4) * diameter[t] ** 2
        velocity = mass / (rho * area)
        reynolds = (rho * velocity * diameter[t]) / VISCOSITY_PA_S
        friction = 4 * BLASIUS_COEFFICIENT * reynolds**BLASIUS_EXPONENT
        d_p[t] = friction * (TUBE_LENGTH_M / diameter[t]) * rho * (velocity**2 / 2)
    return d_p / PSI_PER_PA, diameter
