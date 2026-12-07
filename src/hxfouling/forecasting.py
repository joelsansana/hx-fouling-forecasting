"""Recursive five-step forecasting of the fouling KPI with a Monte-Carlo cone.

Design matrix per step (identical to the research code):

    [ one-hot(product) | dP_lag1 | dP_lag2 | Total mass | Average Tin | Total heat | Average UA ]

* **one-step prediction** (:meth:`FoulingForecaster.predict`) uses the *actual*
  lags of each test row;
* **recursive forecast** (:meth:`FoulingForecaster.forecast`) walks the product
  schedule from a single origin, feeding each prediction back as ``dP_lag1``
  and taking the four covariates from the product's *training* averages;
* **Monte-Carlo cone** (:meth:`FoulingForecaster.monte_carlo_forecast`) repeats
  the recursion, resampling a training covariate row of the product and adding a
  resampled training residual at every step.

Every forecast takes an ``origin_batch_id`` and validates its lags against it
(see :mod:`hxfouling.guard`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.preprocessing import OneHotEncoder

from hxfouling.features import COVARIATE_COLUMNS
from hxfouling.guard import check_batch_ids, guard_enabled
from hxfouling.models import build_model, vip_scores
from hxfouling.schema import LAG_TARGET_COLUMNS, PRODUCT_ID, TARGET, Hx, validate_hx

_log: Final = logging.getLogger(__name__)

#: Columns of the design matrix after the one-hot block, in order.
PREDICTOR_COLUMNS: Final[tuple[str, ...]] = (*LAG_TARGET_COLUMNS, *COVARIATE_COLUMNS)


class _Predictor(Protocol):
    """Anything with a scikit-learn style ``predict`` (fitted pipelines, hybrid models)."""

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...


def _product_key(value: object) -> float:
    """Canonical dictionary key for a product id (floats; ``hash(12.0) == hash(12)``)."""
    return float(value)  # type: ignore[arg-type]  # pandas-stubs types group keys as Hashable


@dataclass(frozen=True)
class ForecastCone:
    """Pointwise median and percentile band of the Monte-Carlo paths (origin value first)."""

    estimate: NDArray[np.float64]
    upper: NDArray[np.float64]
    lower: NDArray[np.float64]
    confidence: float

    def __len__(self) -> int:
        return int(self.estimate.size)


def make_predictor(
    features: pd.DataFrame,
    encoder: OneHotEncoder,
    *,
    fit: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build ``(X, y)`` from a lagged feature frame; fits the encoder on the products when ``fit``."""
    products = features[PRODUCT_ID].to_numpy(dtype=float).reshape(-1, 1)
    onehot = encoder.fit_transform(products) if fit else encoder.transform(products)
    blocks = [np.asarray(onehot, dtype=float)]
    blocks += [features[c].to_numpy(dtype=float).reshape(-1, 1) for c in PREDICTOR_COLUMNS]
    x = np.concatenate(blocks, axis=1)
    y = features[TARGET].to_numpy(dtype=float)
    return x, y


def origin_inputs(
    campaign_features: pd.DataFrame,
    origin_batch_id: float,
    horizon: int = 5,
) -> tuple[NDArray[np.float64], pd.Series]:
    """Guard-safe ``(products, lags)`` for a forecast starting at ``origin_batch_id``.

    ``lags`` is the target of the two batches at or before the origin (a Series
    indexed by batch id, oldest first); ``products`` is the schedule of the
    ``horizon`` batches after it.  Only rows at or before the origin are touched
    for the lags — the actuals of the horizon are never read.
    """
    frame = campaign_features.sort_index()
    origin = float(origin_batch_id)
    if origin not in frame.index.to_numpy(dtype=float):
        msg = f"origin batch id {origin} is not in the campaign frame"
        raise ValueError(msg)
    history = frame.loc[frame.index.to_numpy(dtype=float) <= origin]
    check_batch_ids(history.index.to_numpy(dtype=float), origin)
    lags = history[TARGET].tail(2)
    if len(lags) != 2:
        msg = "two batches at or before the origin are required for the lags"
        raise ValueError(msg)
    schedule = frame.loc[frame.index.to_numpy(dtype=float) > origin].head(horizon)
    products = schedule[PRODUCT_ID].to_numpy(dtype=float)
    if len(products) < horizon:
        _log.warning("schedule holds %d of %d requested steps", len(products), horizon)
    return products, lags


class FoulingForecaster:
    """Fit a data-driven model on training campaigns and forecast from a single origin."""

    hx: Hx
    n_jobs: int
    encoder_: OneHotEncoder | None
    model_: _Predictor | None
    cv_: Any
    rmse_cv_: float | None
    best_params_: dict[str, Any] | None
    vip_: NDArray[np.float64] | None
    x_train_: NDArray[np.float64]
    y_train_: NDArray[np.float64]
    product_averages_: dict[float, NDArray[np.float64]]
    schedule_: dict[float, pd.DataFrame]
    residuals_: NDArray[np.float64]

    def __init__(self, hx: Hx, *, n_jobs: int = 1) -> None:
        self.hx = validate_hx(hx)
        self.n_jobs = n_jobs
        self.model_ = None
        self.cv_ = None
        self.encoder_ = None
        self.rmse_cv_ = None
        self.best_params_ = None
        self.vip_ = None
        self.product_averages_ = {}
        self.schedule_ = {}

    # ------------------------------------------------------------------ fitting
    def fit(
        self,
        train_features: pd.DataFrame,
        model: str | _Predictor = "pls",
        *,
        cv_splits: Sequence[tuple[NDArray[np.intp], NDArray[np.intp]]] | None = None,
    ) -> FoulingForecaster:
        """Fit on ``train_features`` (a lagged frame from training campaigns).

        ``model`` is a name in :data:`hxfouling.models.MODEL_REGISTRY`
        (grid-searched) or an already-fitted estimator with ``predict`` (the
        hybrid models of Phase 2 take this route). Explicit cross-validation
        folds may be supplied for a named model; the legacy split is the default.
        """
        self.encoder_ = OneHotEncoder(sparse_output=False)
        x, y = make_predictor(train_features, self.encoder_, fit=True)
        fitted: _Predictor
        if isinstance(model, str):
            self.cv_ = build_model(model, n_features=x.shape[1], n_jobs=self.n_jobs)
            if cv_splits is not None:
                self.cv_.set_params(cv=list(cv_splits))
                if model == "pls":
                    max_components = min(x.shape[1] - 1, min(len(train) for train, _ in cv_splits))
                    self.cv_.set_params(
                        param_grid={"pls__n_components": list(range(1, max_components + 1))}
                    )
            self.cv_.fit(x, y)
            best: Any = self.cv_.best_estimator_
            fitted = best
            self.rmse_cv_ = float(-self.cv_.best_score_)
            self.best_params_ = dict(self.cv_.best_params_)
            _log.info(
                "[%s] %s: CV RMSE %.4f with %s", self.hx, model, self.rmse_cv_, self.best_params_
            )
            self.vip_ = vip_scores(best.named_steps["pls"], x) if model == "pls" else None
        else:
            self.cv_ = None
            fitted = model
            self.rmse_cv_ = None
            self.best_params_ = None
            self.vip_ = None
        self.model_ = fitted
        self.x_train_ = x
        self.y_train_ = y
        averages = train_features.groupby(PRODUCT_ID)[list(COVARIATE_COLUMNS)].mean()
        self.product_averages_ = {
            _product_key(key): row.to_numpy(dtype=float).reshape(1, -1)
            for key, row in averages.iterrows()
        }
        self.schedule_ = {
            _product_key(key): frame[list(COVARIATE_COLUMNS)]
            for key, frame in train_features.groupby(PRODUCT_ID, sort=False)
        }
        self.residuals_ = y - np.ravel(np.asarray(fitted.predict(x), dtype=float))
        return self

    def _model(self) -> _Predictor:
        """The fitted estimator, or ``RuntimeError`` if :meth:`fit` has not run."""
        if self.model_ is None:
            msg = "FoulingForecaster.fit() must be called first"
            raise RuntimeError(msg)
        return self.model_

    def _encoder(self) -> OneHotEncoder:
        """The fitted one-hot encoder, or ``RuntimeError`` if :meth:`fit` has not run."""
        if self.encoder_ is None:
            msg = "FoulingForecaster.fit() must be called first"
            raise RuntimeError(msg)
        return self.encoder_

    # ------------------------------------------------------------------ prediction
    def predict(self, test_features: pd.DataFrame) -> NDArray[np.float64]:
        """One-step-ahead predictions using each row's own actual lags (flat array)."""
        x, _ = make_predictor(test_features, self._encoder())
        return np.ravel(np.asarray(self._model().predict(x), dtype=float))

    # ------------------------------------------------------------------ forecasting
    def _validate_lags(
        self, lags: pd.Series | Mapping[float, float] | ArrayLike, origin_batch_id: float
    ) -> tuple[float, float]:
        """Return ``(lag2, lag1)`` — older, newer — after checking them against the origin."""
        ids: NDArray[np.float64] | None
        if isinstance(lags, pd.Series):
            ids = lags.index.to_numpy(dtype=float)
            values = lags.to_numpy(dtype=float)
        elif isinstance(lags, Mapping):
            ordered = sorted((float(k), float(v)) for k, v in lags.items())
            ids = np.asarray([k for k, _ in ordered], dtype=float)
            values = np.asarray([v for _, v in ordered], dtype=float)
        else:
            if guard_enabled():
                msg = (
                    "lags given as a plain sequence carry no batch ids and cannot be validated "
                    "against the origin; pass a pandas Series indexed by batch id (oldest first) "
                    "or set HXF_DISABLE_GUARD=1"
                )
                raise ValueError(msg)
            ids = None
            values = np.asarray(lags, dtype=float).reshape(-1)
        if values.size != 2:
            msg = f"exactly two lags are required (older, newer); got {values.size}"
            raise ValueError(msg)
        if ids is not None:
            if not np.all(np.diff(ids) > 0):
                msg = "lags must be ordered oldest first by strictly increasing batch id"
                raise ValueError(msg)
            check_batch_ids(ids, origin_batch_id)
            if guard_enabled() and float(ids[-1]) != float(origin_batch_id):
                msg = (
                    f"the most recent lag must sit at the origin: batch id {ids[-1]} "
                    f"!= origin {origin_batch_id}"
                )
                raise ValueError(msg)
        return float(values[0]), float(values[1])

    def _onehot(self, products: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self._encoder().transform(products.reshape(-1, 1)), dtype=float)

    def _averages_for(self, product: float) -> NDArray[np.float64]:
        try:
            return self.product_averages_[float(product)]
        except KeyError as exc:
            msg = f"product {product} was not in the training campaigns; no covariate averages"
            raise KeyError(msg) from exc

    def _step_matrix(
        self,
        onehot_row: NDArray[np.float64],
        lag1: float,
        lag2: float,
        covariates: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return np.concatenate(
            (onehot_row.reshape(1, -1), [[lag1]], [[lag2]], covariates.reshape(1, -1)), axis=1
        )

    def _step(self, xk: NDArray[np.float64]) -> float:
        return float(np.ravel(np.asarray(self._model().predict(xk), dtype=float))[0])

    def forecast(
        self,
        products: Sequence[float] | NDArray[np.float64],
        lags: pd.Series | Mapping[float, float] | ArrayLike,
        origin_batch_id: float,
    ) -> NDArray[np.float64]:
        """Recursive path ``[dP(origin), step 1, ..., step h]`` along ``products``.

        ``lags`` are the two actual values at ``origin - 1`` and ``origin`` (oldest
        first.  Pass them as a Series indexed by batch id so the origin guard can
        verify them (see :func:`origin_inputs`).
        """
        self._model()
        schedule = np.asarray(products, dtype=float).reshape(-1)
        lag2, lag1 = self._validate_lags(lags, origin_batch_id)
        onehot = self._onehot(schedule)
        y_new, y_old = lag1, lag2
        path = [lag1]
        for k, product in enumerate(schedule):
            xk = self._step_matrix(onehot[k], y_new, y_old, self._averages_for(float(product)))
            yhat = self._step(xk)
            y_old, y_new = y_new, yhat
            path.append(yhat)
        _log.debug("forecast from origin %s: %s", origin_batch_id, np.round(path, 4).tolist())
        return np.asarray(path, dtype=float)

    def monte_carlo_forecast(
        self,
        products: Sequence[float] | NDArray[np.float64],
        lags: pd.Series | Mapping[float, float] | ArrayLike,
        origin_batch_id: float,
        *,
        runs: int = 1000,
        confidence: float = 95.0,
        random_state: int | None = None,
    ) -> ForecastCone:
        """Monte-Carlo cone: pointwise median and ``(100 - c, c)`` percentiles of :meth:`simulate_paths`."""
        self._model()
        if not 0.0 < confidence < 100.0:
            msg = f"confidence must be in (0, 100), got {confidence}"
            raise ValueError(msg)
        paths = self.simulate_paths(
            products, lags, origin_batch_id, runs=runs, random_state=random_state
        )
        return ForecastCone(
            estimate=np.median(paths, axis=0),
            upper=np.percentile(paths, confidence, axis=0),
            lower=np.percentile(paths, 100.0 - confidence, axis=0),
            confidence=float(confidence),
        )

    def simulate_paths(
        self,
        products: Sequence[float] | NDArray[np.float64],
        lags: pd.Series | Mapping[float, float] | ArrayLike,
        origin_batch_id: float,
        *,
        runs: int = 1000,
        random_state: int | None = None,
    ) -> NDArray[np.float64]:
        """Simulate ``runs`` Monte-Carlo paths of the recursion; ``paths[:, 0]`` is the actual at the origin.

        Every run and step resamples a training covariate row of the product
        and adds a resampled training residual to the prediction (which then
        feeds the next step).  Shape ``(runs, steps + 1)``.
        """
        self._model()
        if runs < 1:
            msg = "runs must be >= 1"
            raise ValueError(msg)
        schedule = np.asarray(products, dtype=float).reshape(-1)
        lag2, lag1 = self._validate_lags(lags, origin_batch_id)
        onehot = self._onehot(schedule)
        rng = np.random.default_rng(random_state)
        residuals = self.residuals_
        paths = np.empty((runs, schedule.size + 1))
        paths[:, 0] = lag1
        schedules = [self.schedule_[float(p)] for p in schedule]
        for i in range(runs):
            y_new, y_old = lag1, lag2
            for k, frame in enumerate(schedules):
                covariates = frame.iloc[int(rng.integers(0, len(frame)))].to_numpy(dtype=float)
                xk = self._step_matrix(onehot[k], y_new, y_old, covariates)
                noise = float(residuals[int(rng.integers(0, residuals.size))])
                yhat = self._step(xk) + noise
                y_old, y_new = y_new, yhat
                paths[i, k + 1] = yhat
        return paths


__all__ = [
    "COVARIATE_COLUMNS",
    "PREDICTOR_COLUMNS",
    "ForecastCone",
    "FoulingForecaster",
    "make_predictor",
    "origin_inputs",
]
