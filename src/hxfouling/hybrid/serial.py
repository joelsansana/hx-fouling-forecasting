"""Serial hybrid (``hybrid_model_serial.py``): the mechanistic core as extra regressors of the KPI model.

The core is calibrated once (campaign-mean ``(yf, rho)``); two mechanistic
quantities are computed per modelled batch — the **mean simulated dP** and the
**diameter lost over the batch** (first minus last simulated tube diameter) —
and appended to the full design matrix:

    [ one-hot(product) | dP_lag1 | dP_lag2 | mass | Tin | heat | UA | Mean dP Mech | Diameter ] -> Mean dP

PLS, SVR (the serial script's coarser grid) and GPR are fitted on that matrix
to predict the KPI itself (not a residual).  The plain KPI models are reported
alongside as references.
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
from hxfouling.hybrid.models import build_gpr, build_pls, build_svr_hybrid
from hxfouling.hybrid.parameters import diameter_change, fit_hx_parameters, mech_batch_means
from hxfouling.pipeline import FeatureFrames
from hxfouling.schema import Hx

MECH_MEAN_COLUMN: str = "Mean dP Mech"
DIAMETER_COLUMN: str = "Diameter"
MECH_COLUMNS: tuple[str, ...] = (MECH_MEAN_COLUMN, DIAMETER_COLUMN)


class Serial(HybridStrategy):
    """Grey-box feature augmentation: the core's batch mean and diameter loss feed the KPI model."""

    name: ClassVar[str] = "serial"
    outputs: ClassVar[tuple[str, ...]] = (
        "Mechanistic",
        "PLS",
        "SVR",
        "GPR",
        "Hybrid PLS",
        "Hybrid SVR",
        "Hybrid GPR",
    )

    def __init__(self, hx: Hx, *, random_state: int = 0, n_jobs: int = 1) -> None:
        super().__init__(hx, random_state=random_state, n_jobs=n_jobs)
        self.params_: NDArray[np.float64] | None = None
        self.encoder_: OneHotEncoder | None = None
        self.pls_: Any = None
        self.svr_: Any = None
        self.gpr_: Any = None
        self.forecasters_: dict[str, FoulingForecaster] = {}

    def _mechanistic_features(
        self, resampled: DataFrame, lagged: DataFrame
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(mean simulated dP, diameter lost) per modelled batch of one campaign."""
        assert self.params_ is not None
        means = mech_batch_means(resampled, self.params_, self.hx, lagged.index)
        lost = diameter_change(resampled, self.params_, self.hx, lagged.index)
        return means, lost

    def _augmented(
        self,
        lagged: DataFrame,
        means: NDArray[np.float64],
        lost: NDArray[np.float64],
        *,
        fit: bool,
    ) -> NDArray[np.float64]:
        """The full design matrix with the two mechanistic columns appended."""
        assert self.encoder_ is not None
        x, _ = make_predictor(lagged, self.encoder_, fit=fit)
        return np.column_stack((x, means, lost))

    def fit(self, train: FeatureFrames) -> Self:
        self.params_ = fit_hx_parameters(train.resampled, self.hx)
        means: list[NDArray[np.float64]] = []
        lost: list[NDArray[np.float64]] = []
        for c in campaigns(train):
            m, d = self._mechanistic_features(
                resampled_campaign(train, c), lagged_campaign(train, c)
            )
            means.append(m)
            lost.append(d)
        y = actual_kpi(train)
        y_mech = np.concatenate(means)
        if y_mech.size != y.size:
            msg = (
                f"mechanistic features have {y_mech.size} values for {y.size} modelled rows - the "
                "resampled and feature frames are not aligned"
            )
            raise ValueError(msg)
        self.encoder_ = OneHotEncoder(sparse_output=False)
        x = self._augmented(train.lagged, y_mech, np.concatenate(lost), fit=True)
        self.pls_ = build_pls(x.shape[1], n_jobs=self.n_jobs).fit(x, y).best_estimator_
        self.svr_ = build_svr_hybrid(n_jobs=self.n_jobs).fit(x, y).best_estimator_
        self.gpr_ = build_gpr(n_jobs=self.n_jobs).fit(x, y).best_estimator_
        self.forecasters_ = self._fit_forecasters(train.lagged)
        return self

    def predict(self, test: FeatureFrames) -> HybridPredictions:
        if self.pls_ is None or self.svr_ is None or self.gpr_ is None:
            msg = "Serial.fit() must be called first"
            raise RuntimeError(msg)
        out = self._accumulator()
        for c in campaigns(test):
            resampled = resampled_campaign(test, c)
            lagged = lagged_campaign(test, c)
            means, lost = self._mechanistic_features(resampled, lagged)
            x = self._augmented(lagged, means, lost, fit=False)
            out.add(
                {
                    "Mechanistic": means,
                    "Hybrid PLS": np.ravel(np.asarray(self.pls_.predict(x), dtype=float)),
                    "Hybrid SVR": np.ravel(np.asarray(self.svr_.predict(x), dtype=float)),
                    "Hybrid GPR": np.ravel(np.asarray(self.gpr_.predict(x), dtype=float)),
                }
            )
            self._accumulate_data_driven(out, self.forecasters_, lagged)
        return out.predictions(actual_kpi(test), self.name)


__all__ = ["DIAMETER_COLUMN", "MECH_COLUMNS", "MECH_MEAN_COLUMN", "Serial"]
