"""Run one forecasting experiment and write its artefacts (``metrics.csv``, ``figures/``, ``summary.md``).

Used by ``experiments/forecast_a.py`` and ``experiments/transfer_a_to_b.py`` and
by the notebooks.  The numbers come from :mod:`hxfouling.evaluation`; this
module only decides where they go:

* ``<out_dir>/metrics.csv`` — one row per (model, test campaign), columns
  :data:`hxfouling.evaluation.METRIC_COLUMNS`;
* ``<out_dir>/figures/<model>_prediction.png`` — actual vs one-step prediction
  per test campaign (the script's ``<model>_prediction_A.png``);
* ``<out_dir>/figures/<model>_forecast.png`` — actual vs recursive forecast and
  cone per test campaign (``<model>_forecasting_A.png``);
* ``<out_dir>/figures/metrics_prediction.png`` and ``metrics_forecasting.png`` —
  the paper's RMSE / P-Bias box plots;
* ``<out_dir>/summary.md`` — min / median / max of every box plot.

By default every P-Bias is the correct one.  With ``legacy_pbias=True`` the
P-Bias box plots show the research script's broadcast value (the PLS column is
``n`` times too large) and are labelled as such — for comparison with the
paper's figure only.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd
from pandas import DataFrame

from hxfouling import io as hxio
from hxfouling.evaluation import (
    DEFAULT_CONFIDENCE,
    DEFAULT_HORIZON,
    DEFAULT_MC_RUNS,
    boxplot_frames,
    fit_and_evaluate,
    results_to_frame,
)
from hxfouling.regression import frame_to_markdown
from hxfouling.schema import CAMPAIGN_ID, Hx

_log: Final = logging.getLogger(__name__)

LEGACY_PBIAS_LABEL: Final = "Percent bias / % — script broadcast (legacy: PLS inflated by n)"


def pbias_axis_label(*, legacy: bool) -> str:
    """Y-axis label of the P-Bias box plots; the legacy variant says what it is."""
    return LEGACY_PBIAS_LABEL if legacy else "Percent bias / %"


def _summary_rows(frame: DataFrame) -> DataFrame:
    stats: dict[str, list[Any]] = {"stat": ["min", "median", "max"]}
    for column in frame.columns:
        stats[str(column)] = [frame[column].min(), frame[column].median(), frame[column].max()]
    return pd.DataFrame(stats)


def run_forecasting_experiment(
    train: DataFrame,
    test: DataFrame,
    models: Sequence[str],
    *,
    out_dir: Path,
    hx: Hx,
    horizon: int = DEFAULT_HORIZON,
    mc_runs: int = DEFAULT_MC_RUNS,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
    n_jobs: int = 1,
    legacy_pbias: bool = False,
    figures: bool = True,
    title: str = "",
) -> DataFrame:
    """Fit each model on ``train``, score it on ``test`` and write the artefacts under ``out_dir``.

    Returns the ``metrics.csv`` frame (one row per model and test campaign).
    """
    evaluations = fit_and_evaluate(
        train,
        test,
        models,
        hx=hx,
        horizon=horizon,
        mc_runs=mc_runs,
        confidence=confidence,
        seed=seed,
        n_jobs=n_jobs,
    )
    metrics = pd.concat(
        [results_to_frame(e.results) for e in evaluations.values()], ignore_index=True
    )
    out_dir = Path(out_dir)
    hxio.write_csv(metrics, out_dir / "metrics.csv", index=False)
    frames = boxplot_frames(evaluations, legacy_pbias=legacy_pbias)
    label = pbias_axis_label(legacy=legacy_pbias)
    if figures:
        import matplotlib

        matplotlib.use("Agg")
        from hxfouling.plotting import (
            CampaignPlot,
            ForecastPlot,
            plot_campaigns,
            plot_forecast_grid,
            plot_metric_boxplots,
        )

        fig_dir = out_dir / "figures"
        for e in evaluations.values():
            name = e.model.upper()
            plot_forecast_grid(
                hx,
                e.model,
                [
                    ForecastPlot(
                        campaign_id=r.campaign,
                        batch_ids=r.batch_ids,
                        actual=r.actual,
                        origin_batch_id=r.origin_batch_id,
                        horizon_batch_ids=r.horizon_batch_ids,
                        path=r.path,
                        cone=r.cone,
                    )
                    for r in e.results
                ],
                fig_dir / f"{e.model}_forecast.png",
                title=title
                or f"HX-{hx}: {name} five-step recursive forecast with Monte-Carlo cone",
            )
            plot_campaigns(
                hx,
                [
                    CampaignPlot(campaign_id=r.campaign, actual=r.actual, prediction=r.prediction)
                    for r in e.results
                ],
                fig_dir / f"{e.model}_prediction.png",
                title=title or f"HX-{hx}: {name} one-step prediction on test campaigns",
            )
        plot_metric_boxplots(
            frames["rmse_pred"],
            frames["pbias_pred"],
            fig_dir / "metrics_prediction.png",
            pbias_label=label,
            title=title or f"HX-{hx}: one-step prediction metrics",
        )
        plot_metric_boxplots(
            frames["rmse_fc"],
            frames["pbias_fc"],
            fig_dir / "metrics_forecasting.png",
            pbias_label=label,
            title=title or f"HX-{hx}: five-step forecast metrics",
        )
    _write_summary(
        out_dir / "summary.md",
        frames,
        label,
        models,
        hx,
        horizon,
        mc_runs,
        confidence,
        seed,
        train,
        test,
    )
    _log.info("experiment written to %s", out_dir)
    return metrics


def _write_summary(
    path: Path,
    frames: dict[str, DataFrame],
    label: str,
    models: Sequence[str],
    hx: Hx,
    horizon: int,
    mc_runs: int,
    confidence: float,
    seed: int,
    train: DataFrame,
    test: DataFrame,
) -> None:
    lines = [
        f"# Forecasting experiment — HX-{hx}",
        "",
        f"- models: {', '.join(m.upper() for m in models)}; horizon {horizon}; MC runs {mc_runs}; "
        f"confidence {confidence:g} %; MC seed {seed}.",
        f"- train: {len(train)} lagged rows over {train[CAMPAIGN_ID].nunique()} campaigns; "
        f"test: {len(test)} rows over {test[CAMPAIGN_ID].nunique()} campaigns.",
        (
            "- P-Bias: legacy script broadcast — the PLS column is inflated by the campaign's batch "
            "count (see docs/known-issues.md); shown for comparison with the paper only."
            if label == LEGACY_PBIAS_LABEL
            else "- P-Bias: correct (flat prediction); the script-style value is in `metrics.csv` "
            "as `pbias_pred_script`."
        ),
        "",
        "## One-step prediction",
        "",
        "RMSE / psi:",
        "",
        frame_to_markdown(_summary_rows(frames["rmse_pred"])),
        "",
        "P-Bias / %:",
        "",
        frame_to_markdown(_summary_rows(frames["pbias_pred"])),
        "",
        "## Five-step forecast (path and MC median)",
        "",
        "RMSE / psi:",
        "",
        frame_to_markdown(_summary_rows(frames["rmse_fc"])),
        "",
        "P-Bias / %:",
        "",
        frame_to_markdown(_summary_rows(frames["pbias_fc"])),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


__all__ = ["LEGACY_PBIAS_LABEL", "pbias_axis_label", "run_forecasting_experiment"]
