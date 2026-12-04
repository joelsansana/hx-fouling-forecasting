"""Batch-level feature engineering.

``batch_features`` turns the 10-minute resampled frame into one row per batch:
mean ΔP (the target), trapezoid integrals of mass and heat, the mean of the
per-row UA, mean inlet temperature, the batch ids (as maxima) and the position
within the campaign.  ``add_lags`` appends within-campaign lags of the target
and covariates and drops the rows that cannot carry them.

Neither function writes files; the index of both outputs is ``batch id``.
"""

from __future__ import annotations

import logging
from typing import Final

import numpy as np
import pandas as pd

from hxfouling.schema import (
    ACTIVE_TSC,
    BATCH_ID,
    CAMPAIGN_ID,
    COVARIATE_COLUMNS,
    FEATURE_COLUMNS,
    LAG_COLUMNS_DROPPED,
    Hx,
    col,
)
from hxfouling.units import CP_WATER_KJ_PER_T_K

_log: Final = logging.getLogger(__name__)


def _log_mean_temperature_difference(frame: pd.DataFrame, hx: Hx) -> pd.Series:
    """Log-mean of the inlet/outlet temperature differences at each row.

    ``dTml = (dT2 - dT1) / (ln dT2 - ln dT1)`` with ``dT1 = IN T - CW OUT T`` and
    ``dT2 = OUT T - CW IN T``.  Rows with a non-positive difference yield NaN.
    """
    dt1 = frame[col(hx, "IN T")] - frame[col(hx, "CW OUT T")]
    dt2 = frame[col(hx, "OUT T")] - frame[col(hx, "CW IN T")]
    # A non-positive difference yields NaN on purpose (the row is skipped by the batch
    # mean); silence the NumPy warning at the source instead of a global filter.
    with np.errstate(invalid="ignore", divide="ignore"):
        log_mean: pd.Series = (dt2 - dt1) / (np.log(dt2) - np.log(dt1))
    return log_mean


def batch_features(resampled: pd.DataFrame, hx: Hx) -> pd.DataFrame:
    """One row per batch from a resampled frame (10-minute cadence, ``dx = 1`` integrals).

    All columns are float64, including the ids, exactly like the original artefact.
    The row order is the order in which batches appear in ``resampled``.
    """
    flow = resampled[col(hx, "FLOW")]
    heat = resampled[col(hx, "CW FLOW")] * CP_WATER_KJ_PER_T_K * resampled[col(hx, "DT CW")]
    ua = heat / _log_mean_temperature_difference(resampled, hx)
    records: list[pd.DataFrame] = []
    for batch, grp in resampled.groupby(BATCH_ID, sort=False):
        rows = grp.index
        records.append(
            pd.DataFrame(
                [
                    {
                        "Mean dP": grp[col(hx, "DP")].mean(),
                        "Total mass": np.trapezoid(flow.loc[rows].to_numpy(dtype=float)),
                        "Total heat": np.trapezoid(heat.loc[rows].to_numpy(dtype=float)),
                        "Average UA": ua.loc[rows].mean(),
                        "Average Tin": grp[col(hx, "IN T")].mean(),
                        "PRODUCT ID": grp[col(hx, "PRODUCT ID")].max(),
                        "CAMPAIGN ID": grp[col(hx, "campaign id")].max(),
                        "CAMPAIGN BATCH #": grp[col(hx, "campaign batch #")].max(),
                        "POSITION": grp[ACTIVE_TSC].max(),
                    }
                ],
                index=pd.Index([batch], name=BATCH_ID),
            )
        )
    features = pd.concat(records) if records else pd.DataFrame(columns=list(FEATURE_COLUMNS))
    features = features.reindex(columns=list(FEATURE_COLUMNS))
    return features.astype(float)


def add_lags(features: pd.DataFrame, n_lags: int = 2) -> pd.DataFrame:
    """Append ``n_lags`` within-campaign lags and drop rows that cannot carry them.

    For every lag ``i`` the whole feature frame is shifted by ``i`` rows inside
    each ``CAMPAIGN ID`` and re-joined with a ``_lag{i}`` suffix, except the
    ``PRODUCT ID`` and ``CAMPAIGN BATCH #`` columns, which are not carried forward.
    """
    if n_lags < 1:
        msg = "n_lags must be >= 1"
        raise ValueError(msg)
    out = features.copy()
    for i in range(1, n_lags + 1):
        lag = features.groupby(CAMPAIGN_ID, sort=False).shift(i)
        lag = lag.rename(columns={c: f"{c}_lag{i}" for c in lag.columns})
        lag = lag.drop(columns=[f"{c}_lag{i}" for c in LAG_COLUMNS_DROPPED])
        out = pd.concat((out, lag), axis=1)
    out = out.dropna(axis=0)
    _log.debug("add_lags: %d rows kept of %d", len(out), len(features))
    return out


__all__ = ["COVARIATE_COLUMNS", "add_lags", "batch_features"]
