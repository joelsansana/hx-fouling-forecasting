"""Competitive hybrids (``hybrid_model_competitive.py``): combine independent KPI predictions.

Every model predicts the KPI on its own — the mechanistic core through its
per-batch mean, PLS / SVR / GPR through the Phase 1 one-step models — and the
predictions are combined *afterwards*:

* **Hybrid Weighted** — ``w * mechanistic + (1 - w) * PLS`` with ``w`` fitted by
  least squares on the training campaigns, bounded to ``[0, 1]``;
* **Hybrid PLS**  — a one-component PLS stacked on ``(mechanistic, PLS)``;
* **Hybrid PLS2** — a PLS stacked on ``(mechanistic, PLS, SVR, GPR)``.

The mechanistic stack drops the first two batches of every campaign so that it
lines up with the lagged frame (``dP_mean[2:]`` in the script).
"""

from __future__ import annotations

from typing import Any, ClassVar, Final, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from hxfouling.forecasting import FoulingForecaster
from hxfouling.hybrid.base import (
    HybridPredictions,
    HybridStrategy,
    actual_kpi,
    campaigns,
    lagged_campaign,
    resampled_campaign,
)
from hxfouling.hybrid.models import build_pls
from hxfouling.hybrid.parameters import fit_hx_parameters, mech_batch_means
from hxfouling.pipeline import FeatureFrames
from hxfouling.schema import BATCH_ID, Hx

#: Batches dropped from the head of every campaign's mechanistic stack (the two lag rows).
HEAD_BATCHES_DROPPED: Final = 2


def weighted_fusion(
    y_mech: NDArray[np.float64], y_pls: NDArray[np.float64], weight: ArrayLike
) -> NDArray[np.float64]:
    """``weight * y_mech + (1 - weight) * y_pls`` (the script's ``weighted_fusion``)."""
    return (
        np.asarray(weight, dtype=float) * y_mech + (1.0 - np.asarray(weight, dtype=float)) * y_pls
    )


def fusion_residual(
    weight: ArrayLike, xdata: NDArray[np.float64], ydata: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Residual of the weighted fusion on a ``(mechanistic, PLS)`` stack."""
    return weighted_fusion(xdata[:, 0], xdata[:, 1], weight) - ydata


class Competitive(HybridStrategy):
    """Independent predictions, combined by a fitted weight or a PLS stacker."""

    name: ClassVar[str] = "competitive"
    outputs: ClassVar[tuple[str, ...]] = (
        "Mechanistic",
        "PLS",
        "SVR",
        "GPR",
        "Hybrid Weighted",
        "Hybrid PLS",
        "Hybrid PLS2",
    )

    def __init__(self, hx: Hx, *, random_state: int = 0, n_jobs: int = 1) -> None:
        super().__init__(hx, random_state=random_state, n_jobs=n_jobs)
        self.params_: NDArray[np.float64] | None = None
        self.forecasters_: dict[str, FoulingForecaster] = {}
        self.weight_: NDArray[np.float64] | None = None
        self.stacker1_: Any = None
        self.stacker2_: Any = None

    def _stacks(
        self, frames: FeatureFrames
    ) -> tuple[list[NDArray[np.float64]], dict[str, list[NDArray[np.float64]]]]:
        """Per-campaign mechanistic means (head dropped) and data-driven predictions."""
        assert self.params_ is not None
        mech: list[NDArray[np.float64]] = []
        data_driven: dict[str, list[NDArray[np.float64]]] = {"pls": [], "svr": [], "gpr": []}
        for c in campaigns(frames):
            resampled = resampled_campaign(frames, c)
            lagged = lagged_campaign(frames, c)
            means = mech_batch_means(resampled, self.params_, self.hx, resampled[BATCH_ID].unique())
            mech.append(means[HEAD_BATCHES_DROPPED:])
            for model in data_driven:
                data_driven[model].append(self.forecasters_[model].predict(lagged))
        return mech, data_driven

    def fit(self, train: FeatureFrames) -> Self:
        self.params_ = fit_hx_parameters(train.resampled, self.hx)
        self.forecasters_ = self._fit_forecasters(train.lagged)
        mech, dd = self._stacks(train)
        y = actual_kpi(train)
        y_mech = np.concatenate(mech)
        if y_mech.size != y.size:
            msg = (
                f"mechanistic stack has {y_mech.size} values for {y.size} modelled rows - the "
                "resampled and feature frames are not aligned"
            )
            raise ValueError(msg)
        y_pls, y_svr, y_gpr = (np.concatenate(dd[m]) for m in ("pls", "svr", "gpr"))
        x1 = np.column_stack((y_mech, y_pls))
        x2 = np.column_stack((y_mech, y_pls, y_svr, y_gpr))
        self.weight_ = least_squares(fusion_residual, 0.5, bounds=(0, 1), args=(x1, y)).x
        self.stacker1_ = build_pls(x1.shape[1], n_jobs=self.n_jobs).fit(x1, y).best_estimator_
        self.stacker2_ = build_pls(x2.shape[1], n_jobs=self.n_jobs).fit(x2, y).best_estimator_
        return self

    def predict(self, test: FeatureFrames) -> HybridPredictions:
        if self.params_ is None or self.weight_ is None or self.stacker1_ is None:
            msg = "Competitive.fit() must be called first"
            raise RuntimeError(msg)
        out = self._accumulator()
        for c in campaigns(test):
            resampled = resampled_campaign(test, c)
            lagged = lagged_campaign(test, c)
            means = mech_batch_means(
                resampled, self.params_, self.hx, resampled[BATCH_ID].unique()
            )[HEAD_BATCHES_DROPPED:]
            dd = self._predict_data_driven(self.forecasters_, lagged)
            x1 = np.column_stack((means, dd["pls"]))
            x2 = np.column_stack((means, dd["pls"], dd["svr"], dd["gpr"]))
            out.add(
                {
                    "Mechanistic": means,
                    "PLS": dd["pls"],
                    "SVR": dd["svr"],
                    "GPR": dd["gpr"],
                    "Hybrid Weighted": weighted_fusion(x1[:, 0], x1[:, 1], self.weight_),
                    "Hybrid PLS": np.ravel(self.stacker1_.predict(x1)),
                    "Hybrid PLS2": np.ravel(self.stacker2_.predict(x2)),
                }
            )
        return out.predictions(actual_kpi(test), self.name)


__all__ = ["Competitive", "fusion_residual", "weighted_fusion"]
