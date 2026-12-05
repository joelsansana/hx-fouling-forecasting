"""Shared pieces of the five hybrid strategies.

A strategy is fitted on the training campaigns of one split — a
:class:`~hxfouling.pipeline.FeatureFrames` holding the resampled frame and the
lagged batch features of the *same* campaigns — and predicts every modelled
batch of the test campaigns.  Each strategy declares its ``outputs`` (the
columns of the research scripts' RMSE table) and returns them aligned with
``test.lagged`` row by row (:class:`HybridPredictions`).

Conventions taken from the research scripts and kept literally:

* campaigns are visited in order of appearance in the **resampled** frame;
* the mechanistic prediction is the mean of the simulated dP over each
  batch's resampled rows (:func:`hxfouling.mechanistic.hx_pressure` on the
  campaign's process flow);
* the three data-driven KPI models are the Phase 1 forecasters
  (``FoulingForecaster``) fitted on the lagged training features.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Final, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pandas import DataFrame

from hxfouling.forecasting import FoulingForecaster
from hxfouling.pipeline import FeatureFrames
from hxfouling.schema import BATCH_ID, CAMPAIGN_ID, TARGET, Hx, col, validate_hx

DATA_DRIVEN_MODELS: Final[tuple[str, ...]] = ("pls", "svr", "gpr")


@dataclass(frozen=True)
class HybridPredictions:
    """One strategy's predictions for a split side, aligned with ``lagged`` row by row."""

    outputs: dict[str, NDArray[np.float64]]
    actual: NDArray[np.float64]

    def rmse(self, name: str) -> float:
        """Root mean squared error of output ``name`` against the actual KPI."""
        values = self.outputs[name]
        return float(np.sqrt(np.mean((values - self.actual) ** 2)))

    def rmse_by_output(self) -> dict[str, float]:
        """RMSE of every output, in the strategy's output order."""
        return {name: self.rmse(name) for name in self.outputs}

    def __iter__(self) -> Iterator[tuple[str, NDArray[np.float64]]]:
        return iter(self.outputs.items())

    def __len__(self) -> int:
        return len(self.outputs)


@dataclass
class _Accumulator:
    """Per-output lists of per-campaign arrays, concatenated in campaign order."""

    names: Sequence[str]
    parts: dict[str, list[NDArray[np.float64]]] = field(init=False)

    def __post_init__(self) -> None:
        self.parts = {name: [] for name in self.names}

    def add(self, arrays: Mapping[str, ArrayLike]) -> None:
        for name, values in arrays.items():
            self.parts[name].append(np.asarray(values, dtype=float).reshape(-1))

    def predictions(self, actual: NDArray[np.float64], context: str) -> HybridPredictions:
        outputs: dict[str, NDArray[np.float64]] = {}
        for name in self.names:
            joined = np.concatenate(self.parts[name]) if self.parts[name] else np.empty(0)
            if joined.size != actual.size:
                msg = (
                    f"{context}: output {name!r} has {joined.size} values for {actual.size} "
                    "modelled rows - the resampled and feature frames are not aligned"
                )
                raise ValueError(msg)
            outputs[name] = joined
        return HybridPredictions(outputs=outputs, actual=actual)


def campaigns(frames: FeatureFrames) -> list[float]:
    """Campaign ids of a split side in order of appearance in the resampled frame (no repeats)."""
    return [float(c) for c in frames.resampled[col(frames.hx, "campaign id")].unique()]


def resampled_campaign(frames: FeatureFrames, campaign: float) -> DataFrame:
    """The resampled rows of one campaign."""
    return frames.resampled.loc[frames.resampled[col(frames.hx, "campaign id")] == campaign]


def lagged_campaign(frames: FeatureFrames, campaign: float) -> DataFrame:
    """The modelled (lagged) batches of one campaign."""
    return frames.lagged.loc[frames.lagged[CAMPAIGN_ID] == campaign]


def actual_kpi(frames: FeatureFrames) -> NDArray[np.float64]:
    """The actual KPI of every modelled row, in ``lagged`` order."""
    return frames.lagged[TARGET].to_numpy(dtype=float)


class HybridStrategy(ABC):
    """Base class: ``fit(train)`` then ``predict(test)`` on :class:`FeatureFrames`."""

    name: ClassVar[str]
    outputs: ClassVar[tuple[str, ...]]
    hx: Hx
    random_state: int
    n_jobs: int

    def __init__(self, hx: Hx, *, random_state: int = 0, n_jobs: int = 1) -> None:
        self.hx = validate_hx(hx)
        self.random_state = random_state
        self.n_jobs = n_jobs

    @abstractmethod
    def fit(self, train: FeatureFrames) -> Self: ...

    @abstractmethod
    def predict(self, test: FeatureFrames) -> HybridPredictions: ...

    def _fit_forecasters(self, lagged: DataFrame) -> dict[str, FoulingForecaster]:
        """The three data-driven KPI models on the lagged training features."""
        return {
            model: FoulingForecaster(self.hx, n_jobs=self.n_jobs).fit(lagged, model)
            for model in DATA_DRIVEN_MODELS
        }

    def _predict_data_driven(
        self, forecasters: Mapping[str, FoulingForecaster], campaign: DataFrame
    ) -> dict[str, NDArray[np.float64]]:
        return {m: forecasters[m].predict(campaign) for m in DATA_DRIVEN_MODELS}

    def _accumulator(self) -> _Accumulator:
        return _Accumulator(self.outputs)

    def _flow(self, campaign: DataFrame) -> NDArray[np.float64]:
        return campaign[col(self.hx, "FLOW")].to_numpy(dtype=float)

    def _batch_ids(self, campaign: DataFrame) -> NDArray[np.float64]:
        return campaign[BATCH_ID].to_numpy(dtype=float)

    def _accumulate_data_driven(
        self,
        out: _Accumulator,
        forecasters: Mapping[str, FoulingForecaster],
        lagged: DataFrame,
    ) -> None:
        predictions = self._predict_data_driven(forecasters, lagged)
        out.add({model.upper(): values for model, values in predictions.items()})


__all__ = [
    "DATA_DRIVEN_MODELS",
    "HybridPredictions",
    "HybridStrategy",
    "actual_kpi",
    "campaigns",
    "lagged_campaign",
    "resampled_campaign",
]
