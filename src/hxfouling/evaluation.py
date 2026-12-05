"""Per-campaign evaluation of a fitted forecaster: one-step prediction, recursive forecast, MC cone.

This is the metric loop of the research scripts (``script_fouling_forecasting.py``
and its A→B twin) over the package's :class:`FoulingForecaster`: for every test
campaign, RMSE and P-Bias of the one-step prediction, of the recursive
``horizon``-step path and of the Monte-Carlo median, plus the mean cone width.
Campaigns with fewer than ``horizon + 2`` modelled rows cannot supply two lags
before the origin and are skipped (reported in ``skipped``).

Nothing here writes files; :mod:`hxfouling.experiment` does.  The P-Bias is the
correct one (:func:`hxfouling.metrics.pbias`); the script-style broadcast value
is kept alongside in ``pbias_pred_script`` for comparison with the paper.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandas import DataFrame

from hxfouling.forecasting import ForecastCone, FoulingForecaster, origin_inputs
from hxfouling.metrics import pbias, pbias_script, rmse
from hxfouling.models import MODEL_REGISTRY
from hxfouling.schema import CAMPAIGN_ID, TARGET, Hx

_log: Final = logging.getLogger(__name__)

METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "model",
    "campaign",
    "n_batches",
    "origin_batch",
    "rmse_pred",
    "pbias_pred",
    "pbias_pred_script",
    "rmse_fc",
    "pbias_fc",
    "rmse_mc",
    "pbias_mc",
    "cone_width_mean",
)
DEFAULT_HORIZON: Final = 5
DEFAULT_MC_RUNS: Final = 1000
DEFAULT_CONFIDENCE: Final = 95.0


@dataclass(frozen=True)
class CampaignResult:
    """One test campaign's one-step prediction, recursive path and cone."""

    model: str
    campaign: float
    batch_ids: NDArray[np.float64]
    actual: NDArray[np.float64]
    prediction: NDArray[np.float64]
    origin_batch_id: float
    horizon_batch_ids: NDArray[np.float64]
    path: NDArray[np.float64]
    cone: ForecastCone

    @property
    def n_batches(self) -> int:
        return int(self.actual.size)

    @property
    def horizon(self) -> int:
        return int(self.horizon_batch_ids.size)

    @property
    def metrics(self) -> dict[str, float | str]:
        """The per-campaign row of ``metrics.csv`` (see :data:`METRIC_COLUMNS`)."""
        h = self.horizon
        future = self.actual[-h:]
        return {
            "model": self.model,
            "campaign": self.campaign,
            "n_batches": self.n_batches,
            "origin_batch": self.origin_batch_id,
            "rmse_pred": rmse(self.prediction, self.actual),
            "pbias_pred": pbias(self.prediction, self.actual),
            "pbias_pred_script": pbias_script(self.model, self.prediction, self.actual),
            "rmse_fc": rmse(self.path[1:], future),
            "pbias_fc": pbias(self.path[1:], future),
            "rmse_mc": rmse(self.cone.estimate[1:], future),
            "pbias_mc": pbias(self.cone.estimate[1:], future),
            "cone_width_mean": float(np.mean(self.cone.upper - self.cone.lower)),
        }


@dataclass(frozen=True)
class ForecasterEvaluation:
    """All test campaigns of one fitted model, in frame order, plus the skipped ids."""

    model: str
    results: list[CampaignResult]
    skipped: list[float]


def evaluate_campaign(
    fc: FoulingForecaster,
    campaign_frame: DataFrame,
    *,
    model: str,
    horizon: int = DEFAULT_HORIZON,
    mc_runs: int = DEFAULT_MC_RUNS,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> CampaignResult:
    """Score one campaign: origin ``horizon`` rows before the end, two actual lags, path and cone."""
    sub = campaign_frame.sort_index()
    if len(sub) < horizon + 2:
        msg = f"campaign has {len(sub)} rows; a {horizon}-step forecast needs {horizon + 2}"
        raise ValueError(msg)
    actual = sub[TARGET].to_numpy(dtype=float)
    origin = float(sub.index[-(horizon + 1)])
    products, lags = origin_inputs(sub, origin, horizon)
    path = fc.forecast(products, lags, origin)
    cone = fc.monte_carlo_forecast(
        products, lags, origin, runs=mc_runs, confidence=confidence, random_state=seed
    )
    return CampaignResult(
        model=model,
        campaign=float(sub[CAMPAIGN_ID].to_numpy(dtype=float)[0]),
        batch_ids=sub.index.to_numpy(dtype=float),
        actual=actual,
        prediction=fc.predict(sub),
        origin_batch_id=origin,
        horizon_batch_ids=sub.index.to_numpy(dtype=float)[-(horizon):],
        path=path,
        cone=cone,
    )


def evaluate_forecaster(
    fc: FoulingForecaster,
    test: DataFrame,
    *,
    model: str = "model",
    horizon: int = DEFAULT_HORIZON,
    mc_runs: int = DEFAULT_MC_RUNS,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> ForecasterEvaluation:
    """Score every test campaign in frame order; too-short campaigns are skipped and logged."""
    results: list[CampaignResult] = []
    skipped: list[float] = []
    for _, sub in test.groupby(CAMPAIGN_ID, sort=False):
        campaign = float(sub[CAMPAIGN_ID].to_numpy(dtype=float)[0])
        if len(sub) < horizon + 2:
            skipped.append(campaign)
            continue
        results.append(
            evaluate_campaign(
                fc,
                sub,
                model=model,
                horizon=horizon,
                mc_runs=mc_runs,
                confidence=confidence,
                seed=seed,
            )
        )
    if skipped:
        _log.warning(
            "%s: skipped %d test campaign(s) with fewer than %d rows (no two lags before the origin)",
            model,
            len(skipped),
            horizon + 2,
        )
    return ForecasterEvaluation(model=model, results=results, skipped=skipped)


def results_to_frame(results: Sequence[CampaignResult]) -> DataFrame:
    """``metrics.csv`` rows for a list of campaign results (columns :data:`METRIC_COLUMNS`)."""
    if not results:
        return pd.DataFrame(columns=list(METRIC_COLUMNS))
    frame = pd.DataFrame([r.metrics for r in results])
    return frame.reindex(columns=list(METRIC_COLUMNS))


def fit_and_evaluate(
    train: DataFrame,
    test: DataFrame,
    models: Sequence[str],
    *,
    hx: Hx,
    horizon: int = DEFAULT_HORIZON,
    mc_runs: int = DEFAULT_MC_RUNS,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
    n_jobs: int = 1,
) -> dict[str, ForecasterEvaluation]:
    """Fit each registered model on ``train`` (grid-searched) and evaluate it on ``test``."""
    out: dict[str, ForecasterEvaluation] = {}
    for model in models:
        if model not in MODEL_REGISTRY:
            msg = f"unknown model {model!r}; MODEL_REGISTRY has {sorted(MODEL_REGISTRY)}"
            raise KeyError(msg)
        fc = FoulingForecaster(hx, n_jobs=n_jobs).fit(train, model)
        out[model] = evaluate_forecaster(
            fc,
            test,
            model=model,
            horizon=horizon,
            mc_runs=mc_runs,
            confidence=confidence,
            seed=seed,
        )
    return out


def boxplot_frames(
    evaluations: dict[str, ForecasterEvaluation], *, legacy_pbias: bool = False
) -> dict[str, DataFrame]:
    """Wide frames for the paper's box plots: one column per model, one row per test campaign.

    ``rmse_pred`` / ``pbias_pred`` hold the one-step scores; ``rmse_fc`` /
    ``pbias_fc`` the five-step scores with the Monte-Carlo median as ``MC-<model>``
    (column order ``PLS, MC-PLS, SVR, MC-SVR, ...`` as in the research script).
    ``legacy_pbias`` selects the script-style broadcast P-Bias for the P-Bias frames.
    """
    pbias_column = "pbias_pred_script" if legacy_pbias else "pbias_pred"
    frames: dict[str, DataFrame] = {}
    for key, column in (("rmse_pred", "rmse_pred"), ("pbias_pred", pbias_column)):
        frames[key] = pd.concat(
            [
                results_to_frame(e.results).set_index("campaign")[column].rename(e.model.upper())
                for e in evaluations.values()
            ],
            axis=1,
        )
    forecast: list[pd.Series] = []
    bias: list[pd.Series] = []
    for e in evaluations.values():
        frame = results_to_frame(e.results).set_index("campaign")
        forecast += [
            frame["rmse_fc"].rename(e.model.upper()),
            frame["rmse_mc"].rename(f"MC-{e.model.upper()}"),
        ]
        bias += [
            frame["pbias_fc"].rename(e.model.upper()),
            frame["pbias_mc"].rename(f"MC-{e.model.upper()}"),
        ]
    frames["rmse_fc"] = pd.concat(forecast, axis=1)
    frames["pbias_fc"] = pd.concat(bias, axis=1)
    return frames


__all__ = [
    "METRIC_COLUMNS",
    "CampaignResult",
    "ForecasterEvaluation",
    "boxplot_frames",
    "evaluate_campaign",
    "evaluate_forecaster",
    "fit_and_evaluate",
    "results_to_frame",
]
