"""The artefact chain as one call: raw export -> clean -> resampled -> features -> lags.

:func:`run_pipeline` composes the Phase 1 stages without writing anything;
:func:`synthetic_pipeline` feeds it the generator so every experiment runner
and notebook can run the full chain on synthetic data with one call.  The
frames keep the same names as the files the research code produced
(``clean``, ``clean_resample``, ``features``) plus the lagged modelling frame.

:func:`synthetic_feature_frames` starts one level down (the resampled frame),
which is where the hybrid research scripts read their data; its dP follows the
mechanistic core so the hybrid strategies have a core to fit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Final

from pandas import DataFrame

from hxfouling.features import add_lags, batch_features
from hxfouling.processing import DataProcessor
from hxfouling.schema import Hx
from hxfouling.synthetic import (
    DEFAULT_BATCH_MINUTES,
    make_synthetic_raw,
    make_synthetic_resampled,
)

_log: Final = logging.getLogger(__name__)

DEFAULT_RESAMPLE: Final = "10min"
DEFAULT_MIN_BATCHES: Final = 5
DEFAULT_N_CAMPAIGNS: Final = 8
DEFAULT_N_BATCHES: Final = 20
DEFAULT_N_PRODUCTS: Final = 4


@dataclass(frozen=True)
class FeatureFrames:
    """Resampled frame, batch features and lagged modelling frame of one train."""

    hx: Hx
    resampled: DataFrame
    features: DataFrame
    lagged: DataFrame

    def __post_init__(self) -> None:
        _log.debug(
            "[%s] frames: %d resampled rows -> %d batches -> %d lagged rows",
            self.hx,
            len(self.resampled),
            len(self.features),
            len(self.lagged),
        )


@dataclass(frozen=True)
class PipelineFrames(FeatureFrames):
    """:class:`FeatureFrames` plus the clean frame of the raw chain."""

    clean: DataFrame

    def __post_init__(self) -> None:
        _log.info(
            "[%s] pipeline: %d clean rows -> %d resampled -> %d batches -> %d lagged rows",
            self.hx,
            len(self.clean),
            len(self.resampled),
            len(self.features),
            len(self.lagged),
        )


def feature_frames(resampled: DataFrame, hx: Hx, *, n_lags: int = 2) -> FeatureFrames:
    """Batch features and their lags from a resampled frame."""
    features = batch_features(resampled, hx)
    return FeatureFrames(
        hx=hx, resampled=resampled, features=features, lagged=add_lags(features, n_lags)
    )


def run_pipeline(
    raw: DataFrame,
    hx: Hx,
    *,
    resample: str = DEFAULT_RESAMPLE,
    min_batches: int = DEFAULT_MIN_BATCHES,
    n_lags: int = 2,
) -> PipelineFrames:
    """Run the chain on a raw-schema frame ``raw`` (see :class:`DataProcessor`)."""
    proc = DataProcessor(raw, hx)
    resampled = proc.preprocess(resample=resample, min_batches=min_batches)
    frames = feature_frames(resampled, proc.hx, n_lags=n_lags)
    return PipelineFrames(
        hx=frames.hx,
        resampled=frames.resampled,
        features=frames.features,
        lagged=frames.lagged,
        clean=proc.clean_frame(),
    )


def synthetic_pipeline(
    hx: Hx,
    *,
    seed: int = 0,
    n_campaigns: int = DEFAULT_N_CAMPAIGNS,
    n_batches: int = DEFAULT_N_BATCHES,
    n_products: int = DEFAULT_N_PRODUCTS,
    batch_minutes: tuple[int, int] = DEFAULT_BATCH_MINUTES,
    resample: str = DEFAULT_RESAMPLE,
    min_batches: int = DEFAULT_MIN_BATCHES,
    n_lags: int = 2,
) -> PipelineFrames:
    """:func:`run_pipeline` on a synthetic raw frame from :func:`make_synthetic_raw`."""
    raw = make_synthetic_raw(
        hx,
        seed=seed,
        n_campaigns=n_campaigns,
        n_batches=n_batches,
        n_products=n_products,
        batch_minutes=batch_minutes,
    )
    return run_pipeline(raw, hx, resample=resample, min_batches=min_batches, n_lags=n_lags)


def synthetic_feature_frames(
    hx: Hx,
    *,
    seed: int = 0,
    n_campaigns: int = DEFAULT_N_CAMPAIGNS,
    n_batches: int = DEFAULT_N_BATCHES,
    n_products: int = DEFAULT_N_PRODUCTS,
    n_lags: int = 2,
) -> FeatureFrames:
    """:func:`feature_frames` on :func:`make_synthetic_resampled` (the hybrid stand-in)."""
    resampled = make_synthetic_resampled(
        hx, seed=seed, n_campaigns=n_campaigns, n_batches=n_batches, n_products=n_products
    )
    return feature_frames(resampled, hx, n_lags=n_lags)


__all__ = [
    "DEFAULT_N_BATCHES",
    "DEFAULT_N_CAMPAIGNS",
    "DEFAULT_N_PRODUCTS",
    "FeatureFrames",
    "PipelineFrames",
    "feature_frames",
    "run_pipeline",
    "synthetic_feature_frames",
    "synthetic_pipeline",
]
