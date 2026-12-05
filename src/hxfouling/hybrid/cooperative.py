"""Cooperative hybrids (the three ``hybrid_model_cooperative_*.py`` scripts): the core plus a learned correction.

The mechanistic core is calibrated once (campaign-mean ``(yf, rho)``); a PLS and
an MLP then learn the core's **error**, and the correction is added back.  The
three variants differ only in *where* the error is measured and what the error
model sees (documented in ``docs/hybrid.md``):

===================  ================================  ============================================
variant              error learned                      inputs of the error model
===================  ================================  ============================================
``cooperative_high``  KPI - core batch mean (per batch)   one-hot(product), ``Total mass``
``cooperative_high2`` KPI - core batch mean (per batch)   the full design matrix: one-hot(product),
                                                        ``dP_lag1``, ``dP_lag2``, mass, Tin, heat, UA
``cooperative_low``   dP - core dP (per resampled row)    one-hot(product), process flow (per row)
===================  ================================  ============================================

Both error models are fitted with the research grids; the MLP is seeded.  The
plain PLS / SVR / GPR KPI models are reported alongside as references.
"""

from __future__ import annotations

from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame
from sklearn.preprocessing import OneHotEncoder

from hxfouling.forecasting import FoulingForecaster, make_predictor
from hxfouling.hybrid.base import (
    HybridPredictions,
    HybridStrategy,
    actual_kpi,
    campaigns,
    lagged_campaign,
    resampled_campaign,
)
from hxfouling.hybrid.models import build_mlp, build_pls
from hxfouling.hybrid.parameters import (
    batch_means,
    fit_hx_parameters,
    mech_batch_means,
    simulate_campaign,
)
from hxfouling.pipeline import FeatureFrames
from hxfouling.schema import PRODUCT_ID, TARGET, Hx, col

ERROR_COLUMN: str = "Mech Error"


class _Cooperative(HybridStrategy):
    """Shared state and fitting: core parameters, PLS / MLP error models, the three KPI forecasters."""

    def __init__(self, hx: Hx, *, random_state: int = 0, n_jobs: int = 1) -> None:
        super().__init__(hx, random_state=random_state, n_jobs=n_jobs)
        self.params_: NDArray[np.float64] | None = None
        self.encoder_: OneHotEncoder | None = None
        self.pls_: Any = None
        self.mlp_: Any = None
        self.forecasters_: dict[str, FoulingForecaster] = {}

    def _fit_error_models(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        self.pls_ = build_pls(x.shape[1], n_jobs=self.n_jobs).fit(x, y).best_estimator_
        self.mlp_ = (
            build_mlp(x.shape[1], n_jobs=self.n_jobs, random_state=self.random_state)
            .fit(x, y)
            .best_estimator_
        )

    def _corrections(
        self, x: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self.pls_ is None or self.mlp_ is None:
            msg = f"{type(self).__name__}.fit() must be called first"
            raise RuntimeError(msg)
        return (
            np.ravel(np.asarray(self.pls_.predict(x), dtype=float)),
            np.ravel(np.asarray(self.mlp_.predict(x), dtype=float)),
        )

    def _batch_error(self, train: FeatureFrames) -> NDArray[np.float64]:
        """KPI minus the core's batch mean, over the modelled (lagged) batches of every campaign."""
        assert self.params_ is not None
        return np.concatenate(
            [
                lagged_campaign(train, c)[TARGET].to_numpy(dtype=float)
                - mech_batch_means(
                    resampled_campaign(train, c),
                    self.params_,
                    self.hx,
                    lagged_campaign(train, c).index,
                )
                for c in campaigns(train)
            ]
        )

    def _sample_error(self, train: FeatureFrames) -> NDArray[np.float64]:
        """dP minus the core's dP, over every resampled row of every campaign."""
        assert self.params_ is not None
        return np.concatenate(
            [
                resampled_campaign(train, c)[col(self.hx, "DP")].to_numpy(dtype=float)
                - simulate_campaign(resampled_campaign(train, c), self.params_, self.hx)[0]
                for c in campaigns(train)
            ]
        )


class CooperativeHigh(_Cooperative):
    """KPI-level cooperation with a minimal error model (one-hot product + total mass)."""

    name: ClassVar[str] = "cooperative_high"
    outputs: ClassVar[tuple[str, ...]] = (
        "Mechanistic",
        "Mechanistic+PLS",
        "Mechanistic+MLP",
        "PLS",
        "SVR",
        "GPR",
    )

    def _design(self, frame: DataFrame, *, fit: bool) -> NDArray[np.float64]:
        assert self.encoder_ is not None
        products = frame[[PRODUCT_ID]].to_numpy(dtype=float)
        onehot = self.encoder_.fit_transform(products) if fit else self.encoder_.transform(products)
        return np.concatenate(
            (np.asarray(onehot, dtype=float), frame[["Total mass"]].to_numpy(dtype=float)), axis=1
        )

    def fit(self, train: FeatureFrames) -> Self:
        self.params_ = fit_hx_parameters(train.resampled, self.hx)
        error = self._batch_error(train)
        frame = train.lagged.copy()
        if error.size != len(frame):
            msg = f"batch error has {error.size} values for {len(frame)} modelled rows"
            raise ValueError(msg)
        frame[ERROR_COLUMN] = error
        self.encoder_ = OneHotEncoder(sparse_output=False)
        x = self._design(frame, fit=True)
        self._fit_error_models(x, frame[ERROR_COLUMN].to_numpy(dtype=float))
        self.forecasters_ = self._fit_forecasters(train.lagged)
        return self

    def predict(self, test: FeatureFrames) -> HybridPredictions:
        if self.params_ is None:
            msg = "CooperativeHigh.fit() must be called first"
            raise RuntimeError(msg)
        out = self._accumulator()
        for c in campaigns(test):
            resampled = resampled_campaign(test, c)
            lagged = lagged_campaign(test, c)
            means = mech_batch_means(resampled, self.params_, self.hx, lagged.index)
            corr_pls, corr_mlp = self._corrections(self._design(lagged, fit=False))
            out.add(
                {
                    "Mechanistic": means,
                    "Mechanistic+PLS": means + corr_pls,
                    "Mechanistic+MLP": means + corr_mlp,
                }
            )
            self._accumulate_data_driven(out, self.forecasters_, lagged)
        return out.predictions(actual_kpi(test), self.name)


class CooperativeHigh2(CooperativeHigh):
    """KPI-level cooperation whose error model sees the full design matrix (lags and all covariates)."""

    name: ClassVar[str] = "cooperative_high2"

    def _design(self, frame: DataFrame, *, fit: bool) -> NDArray[np.float64]:
        assert self.encoder_ is not None
        x, _ = make_predictor(frame, self.encoder_, fit=fit)
        return x


class CooperativeLow(_Cooperative):
    """Sample-level cooperation: the correction is learned per resampled row and added before averaging."""

    name: ClassVar[str] = "cooperative_low"
    outputs: ClassVar[tuple[str, ...]] = CooperativeHigh.outputs

    def _design(self, resampled: DataFrame, *, fit: bool) -> NDArray[np.float64]:
        assert self.encoder_ is not None
        products = resampled[[col(self.hx, "PRODUCT ID")]].to_numpy(dtype=float)
        onehot = self.encoder_.fit_transform(products) if fit else self.encoder_.transform(products)
        flow = resampled[[col(self.hx, "FLOW")]].to_numpy(dtype=float)
        return np.concatenate((np.asarray(onehot, dtype=float), flow), axis=1)

    def fit(self, train: FeatureFrames) -> Self:
        self.params_ = fit_hx_parameters(train.resampled, self.hx)
        error = self._sample_error(train)
        frame = train.resampled.copy()
        if error.size != len(frame):
            msg = f"sample error has {error.size} values for {len(frame)} resampled rows"
            raise ValueError(msg)
        frame[ERROR_COLUMN] = error
        self.encoder_ = OneHotEncoder(sparse_output=False)
        x = self._design(frame, fit=True)
        self._fit_error_models(x, frame[ERROR_COLUMN].to_numpy(dtype=float))
        self.forecasters_ = self._fit_forecasters(train.lagged)
        return self

    def predict(self, test: FeatureFrames) -> HybridPredictions:
        if self.params_ is None:
            msg = "CooperativeLow.fit() must be called first"
            raise RuntimeError(msg)
        out = self._accumulator()
        for c in campaigns(test):
            resampled = resampled_campaign(test, c)
            lagged = lagged_campaign(test, c)
            core = simulate_campaign(resampled, self.params_, self.hx)[0]
            corr_pls, corr_mlp = self._corrections(self._design(resampled, fit=False))
            sample_batches = resampled["batch id"]
            out.add(
                {
                    "Mechanistic": batch_means(core, sample_batches, lagged.index),
                    "Mechanistic+PLS": batch_means(core + corr_pls, sample_batches, lagged.index),
                    "Mechanistic+MLP": batch_means(core + corr_mlp, sample_batches, lagged.index),
                }
            )
            self._accumulate_data_driven(out, self.forecasters_, lagged)
        return out.predictions(actual_kpi(test), self.name)


__all__ = ["ERROR_COLUMN", "CooperativeHigh", "CooperativeHigh2", "CooperativeLow"]
