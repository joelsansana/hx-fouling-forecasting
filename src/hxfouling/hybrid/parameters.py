"""The mechanistic parameter fit shared by every hybrid strategy.

The research scripts fit ``(yf, rho)`` of :func:`hxfouling.mechanistic.hx_pressure`
campaign by campaign with ``scipy.optimize.least_squares`` (Levenberg-Marquardt,
start ``(1e-6, 1000)``) on the campaign's process flow and dP, then average the
per-campaign parameters — the mean pair is the campaign-invariant core every
strategy uses.  ``fun_opt`` is the residual, kept under its research name.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pandas import DataFrame
from scipy.optimize import least_squares

from hxfouling.mechanistic import hx_pressure
from hxfouling.schema import BATCH_ID, Hx, col

#: The research scripts' starting point for ``(yf, rho)``.
INITIAL_GUESS: Final[tuple[float, float]] = (1e-6, 1000.0)


def fun_opt(
    k: ArrayLike, xdata: NDArray[np.float64], ydata: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Residual of the mechanistic core: ``HX_pressure(xdata, k)[0] - ydata``."""
    simulated, _ = hx_pressure(xdata, k)
    return simulated - np.asarray(ydata, dtype=np.float64)


def fit_campaign_parameters(flow: ArrayLike, dp: ArrayLike) -> NDArray[np.float64]:
    """``(yf, rho)`` of one campaign: least squares on its flow / dP series."""
    flow_array = np.asarray(flow, dtype=float)
    dp_array = np.asarray(dp, dtype=float)
    solution = least_squares(fun_opt, INITIAL_GUESS, method="lm", args=(flow_array, dp_array))
    return np.array([float(value) for value in solution.x], dtype=float)


def fit_hx_parameters(resampled: DataFrame, hx: Hx) -> NDArray[np.float64]:
    """The campaign-mean ``(yf, rho)``: every campaign fitted, then averaged (the scripts' ``params``)."""
    campaign_col = col(hx, "campaign id")
    per_campaign = [
        fit_campaign_parameters(
            frame[col(hx, "FLOW")].to_numpy(dtype=float),
            frame[col(hx, "DP")].to_numpy(dtype=float),
        )
        for frame in (
            resampled.loc[resampled[campaign_col] == c] for c in resampled[campaign_col].unique()
        )
    ]
    return np.mean(np.asarray(per_campaign), axis=0)


def batch_means(
    values: ArrayLike, sample_batches: ArrayLike, batch_ids: ArrayLike
) -> NDArray[np.float64]:
    """Mean of ``values`` over the rows of each id in ``batch_ids`` (``values`` aligned with ``sample_batches``)."""
    values = np.asarray(values, dtype=float).reshape(-1)
    sample_batches = np.asarray(sample_batches, dtype=float).reshape(-1)
    means = []
    for batch in np.asarray(batch_ids, dtype=float).reshape(-1):
        mask = sample_batches == batch
        if not mask.any():
            msg = f"batch {batch:g} has no rows in the resampled campaign frame"
            raise ValueError(msg)
        means.append(values[mask].mean())
    return np.asarray(means, dtype=float)


def simulate_campaign(
    campaign: DataFrame, params: ArrayLike, hx: Hx
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(dP_psi, D_m)`` of the mechanistic core over a campaign's resampled rows."""
    return hx_pressure(campaign[col(hx, "FLOW")].to_numpy(dtype=float), params)


def mech_batch_means(
    campaign: DataFrame, params: ArrayLike, hx: Hx, batch_ids: ArrayLike
) -> NDArray[np.float64]:
    """Mean simulated dP per batch (the scripts' ``dP_mean``)."""
    predicted, _ = simulate_campaign(campaign, params, hx)
    return batch_means(predicted, campaign[BATCH_ID], batch_ids)


def diameter_change(
    campaign: DataFrame, params: ArrayLike, hx: Hx, batch_ids: ArrayLike
) -> NDArray[np.float64]:
    """First-minus-last simulated tube diameter over each batch (the serial strategy's regressor)."""
    _, diameter = simulate_campaign(campaign, params, hx)
    sample_batches = campaign[BATCH_ID].to_numpy(dtype=float)
    changes = []
    for batch in np.asarray(batch_ids, dtype=float).reshape(-1):
        mask = sample_batches == batch
        if not mask.any():
            msg = f"batch {batch:g} has no rows in the resampled campaign frame"
            raise ValueError(msg)
        changes.append(diameter[mask][0] - diameter[mask][-1])
    return np.asarray(changes, dtype=float)


__all__ = [
    "INITIAL_GUESS",
    "batch_means",
    "diameter_change",
    "fit_campaign_parameters",
    "fit_hx_parameters",
    "fun_opt",
    "mech_batch_means",
    "simulate_campaign",
]
