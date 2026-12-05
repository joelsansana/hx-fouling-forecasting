"""PLS prediction cone — ``pls_cone.py`` as code.

The research notebook-style script fitted a PLS model on the training
campaigns, predicted every row of a test campaign one step ahead, and then
rolled the last ``horizon`` batches forward 10 000 times, resampling at every
step a training covariate row of the batch's product and a training residual
(the same scheme as :meth:`FoulingForecaster.monte_carlo_forecast`).  Its cone
is anchored at the **predicted** value at the origin — not the actual — and
reported as the pointwise median with the ``(100 - c, c)`` percentiles.

:func:`pls_prediction_cone` reproduces that on a fitted forecaster; the
origin's lags come from the guard-safe :func:`~hxfouling.forecasting.origin_inputs`.
The MC scheme itself is unchanged (bit-identical to the forecaster's cone for
the same seed); only the anchor and the default run count (10 000) differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame

from hxfouling.forecasting import FoulingForecaster, origin_inputs
from hxfouling.schema import TARGET

DEFAULT_CONE_RUNS: Final = 10_000  # pls_cone.py's loop count
DEFAULT_HORIZON: Final = 5
DEFAULT_CONFIDENCE: Final = 95.0


@dataclass(frozen=True)
class PLSPredictionCone:
    """One campaign's one-step predictions, recursive MC cone and the paths behind it."""

    batch_ids: NDArray[np.float64]
    actual: NDArray[np.float64]
    one_step: NDArray[np.float64]
    origin_batch_id: float
    horizon_batch_ids: NDArray[np.float64]
    estimate: NDArray[np.float64]
    upper: NDArray[np.float64]
    lower: NDArray[np.float64]
    paths: NDArray[np.float64]
    confidence: float

    def __len__(self) -> int:
        return int(self.estimate.size)

    @property
    def horizon(self) -> int:
        return int(self.horizon_batch_ids.size)

    @property
    def width(self) -> NDArray[np.float64]:
        """Pointwise ``upper - lower`` (zero at the anchor)."""
        return self.upper - self.lower


def pls_prediction_cone(
    fc: FoulingForecaster,
    campaign: DataFrame,
    origin_batch_id: float,
    *,
    horizon: int = DEFAULT_HORIZON,
    runs: int = DEFAULT_CONE_RUNS,
    confidence: float = DEFAULT_CONFIDENCE,
    random_state: int | None = None,
) -> PLSPredictionCone:
    """One-step PLS predictions up to ``origin_batch_id`` and a ``runs``-path MC cone over the next ``horizon`` batches."""
    if runs < 1:
        msg = "runs must be >= 1"
        raise ValueError(msg)
    if not 0.0 < confidence < 100.0:
        msg = f"confidence must be in (0, 100), got {confidence}"
        raise ValueError(msg)
    sub = campaign.sort_index()
    if len(sub) < horizon + 2:
        msg = f"campaign has {len(sub)} rows; a {horizon}-step forecast needs {horizon + 2}"
        raise ValueError(msg)
    origin = float(origin_batch_id)
    history = sub.loc[sub.index.to_numpy(dtype=float) <= origin]
    if len(history) < 3:
        msg = "the origin must be at least the third row of the campaign (one-step prediction + two lags)"
        raise ValueError(msg)
    one_step = fc.predict(history)
    products, lags = origin_inputs(sub, origin, horizon)
    paths = fc.simulate_paths(products, lags, origin, runs=runs, random_state=random_state)[:, 1:]
    anchor = np.asarray([one_step[-1]])
    return PLSPredictionCone(
        batch_ids=sub.index.to_numpy(dtype=float),
        actual=sub[TARGET].to_numpy(dtype=float),
        one_step=one_step,
        origin_batch_id=origin,
        horizon_batch_ids=sub.index.to_numpy(dtype=float)[-horizon:],
        estimate=np.concatenate((anchor, np.median(paths, axis=0))),
        upper=np.concatenate((anchor, np.percentile(paths, confidence, axis=0))),
        lower=np.concatenate((anchor, np.percentile(paths, 100.0 - confidence, axis=0))),
        paths=paths,
        confidence=float(confidence),
    )


__all__ = ["DEFAULT_CONE_RUNS", "PLSPredictionCone", "pls_prediction_cone"]
