"""Forecast-origin guard (ruling R7).

A recursive forecast must only be fed values that were **known at the origin**.
``check_origin`` refuses any feature frame in which a row with ``batch id``
greater than the origin contributed to the inputs, and
:meth:`hxfouling.forecasting.FoulingForecaster.forecast` validates its ``lags``
the same way.

``HXF_DISABLE_GUARD=1`` turns the guard off.  It exists only so the test suite
can prove the guard is live (``tests/test_guard.py`` fails when it is set).
"""

from __future__ import annotations

import logging
import os
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from hxfouling.schema import BATCH_ID

_log: Final = logging.getLogger(__name__)

ENV_DISABLE_GUARD: Final = "HXF_DISABLE_GUARD"


class FutureDataError(ValueError):
    """Raised when rows after the forecast origin contributed to the forecast inputs."""


def guard_enabled() -> bool:
    """Read the switch at call time (no import-time side effects)."""
    return os.environ.get(ENV_DISABLE_GUARD, "").strip() != "1"


def batch_ids_of(features: pd.DataFrame) -> NDArray[np.float64]:
    """Batch ids of a feature frame: its index when that is the id, else the ``batch id`` column."""
    if features.index.name == BATCH_ID:
        return np.asarray(features.index, dtype=float)
    if BATCH_ID in features.columns:
        return features[BATCH_ID].to_numpy(dtype=float)
    msg = f"cannot locate batch ids: index is not named {BATCH_ID!r} and no such column exists"
    raise ValueError(msg)


def check_batch_ids(batch_ids: NDArray[np.float64], origin_batch_id: float) -> None:
    """Raise :class:`FutureDataError` if any ``batch_ids`` value is greater than ``origin_batch_id``."""
    if not guard_enabled():
        _log.debug("origin guard disabled via %s", ENV_DISABLE_GUARD)
        return
    future = np.asarray(batch_ids, dtype=float) > float(origin_batch_id)
    if future.any():
        offending = np.asarray(batch_ids, dtype=float)[future]
        msg = (
            f"{int(future.sum())} row(s) with batch id > origin {origin_batch_id} "
            f"(max offending batch id {offending.max()}) contributed to the forecast inputs"
        )
        raise FutureDataError(msg)


def check_origin(features: pd.DataFrame, origin_batch_id: float) -> None:
    """Refuse ``features`` if any row after ``origin_batch_id`` is present.

    Pass the frame the lags (or any other actuals) were taken from.  The product
    schedule is *not* an input to this check: it is known in advance by protocol.
    """
    check_batch_ids(batch_ids_of(features), origin_batch_id)
