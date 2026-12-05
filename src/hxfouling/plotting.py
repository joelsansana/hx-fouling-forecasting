"""Figures for the CLI: actual vs forecast with the Monte-Carlo cone.

Importing this module imports matplotlib; the CLI selects the ``Agg`` backend
before importing it so nothing needs a display.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame

from hxfouling.schema import Hx

if (
    TYPE_CHECKING
):  # type-hint only: plotting must not pull the model modules (and their extras) at import
    from hxfouling.forecasting import ForecastCone

STYLE: str = "seaborn-v0_8-whitegrid"


@dataclass(frozen=True)
class CampaignPlot:
    """One test campaign's actual and one-step-predicted KPI (batch order)."""

    campaign_id: float
    actual: NDArray[np.float64]
    prediction: NDArray[np.float64]


@dataclass(frozen=True)
class ForecastPlot:
    """One test campaign's actual KPI, recursive path and cone from a single origin."""

    campaign_id: float
    batch_ids: NDArray[np.float64]
    actual: NDArray[np.float64]
    origin_batch_id: float
    horizon_batch_ids: NDArray[np.float64]
    path: NDArray[np.float64]
    cone: ForecastCone | None


def plot_forecast(
    hx: Hx,
    campaign_id: float,
    batch_ids: NDArray[np.float64],
    actual: NDArray[np.float64],
    origin_batch_id: float,
    horizon_batch_ids: NDArray[np.float64],
    path: NDArray[np.float64],
    cone: ForecastCone | None,
    out_path: Path,
    *,
    title: str = "",
) -> Path:
    """Save a campaign's actual ΔP, the recursive forecast and the cone; return the path."""
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(batch_ids, actual, "o--", color="k", lw=1, ms=4, label="Actual")
    x = np.concatenate(([origin_batch_id], horizon_batch_ids))
    ax.plot(x, path, "v-", color="tab:blue", lw=1.5, ms=5, label="Recursive forecast")
    if cone is not None:
        ax.plot(x, cone.estimate, "s--", color="tab:green", lw=1, ms=4, label="MC median")
        ax.fill_between(
            x,
            cone.lower,
            cone.upper,
            color="tab:green",
            alpha=0.2,
            lw=0,
            label=f"{cone.confidence:g} % MC cone",
        )
    ax.axvline(origin_batch_id, color="tab:red", ls=":", lw=1, label="Origin")
    ax.set_xlabel("Batch id")
    ax.set_ylabel("Fouling KPI (mean dP) / psi")
    ax.set_title(title or f"HX-{hx} campaign {campaign_id:g}: 5-step recursive forecast")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_campaigns(hx: Hx, rows: list[CampaignPlot], out_path: Path, *, title: str = "") -> Path:
    """Small multiples of actual vs one-step prediction per test campaign (like the paper figure)."""
    plt.style.use(STYLE)
    n = max(1, len(rows))
    ncols = min(4, n)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False
    )
    for ax, rec in zip(axes.ravel(), rows, strict=False):
        x = np.arange(1, len(rec.actual) + 1)
        ax.plot(x, rec.actual, "o--", color="k", lw=1, ms=4, label="Actual")
        ax.plot(x, rec.prediction, "v--", color="tab:blue", lw=1, ms=4, label="Prediction")
        ax.set_title(f"Campaign {rec.campaign_id:g}", fontsize=10)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    axes[0, 0].set_ylabel("Fouling KPI / psi")
    axes[-1, 0].set_xlabel("Batches within campaign")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title or f"HX-{hx}: one-step prediction on test campaigns")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _grid(rows: Sequence[ForecastPlot] | Sequence[CampaignPlot]) -> tuple[Any, Any]:
    n = max(1, len(rows))
    ncols = min(4, n)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False
    )
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes


def plot_forecast_grid(
    hx: Hx,
    model: str,
    rows: list[ForecastPlot],
    out_path: Path,
    *,
    title: str = "",
) -> Path:
    """Small multiples of actual vs recursive forecast + cone per test campaign (paper figure)."""
    plt.style.use(STYLE)
    fig, axes = _grid(rows)
    label = model.upper()
    for ax, rec in zip(axes.ravel(), rows, strict=False):
        x = np.arange(1, len(rec.actual) + 1)
        xx = x[-(len(rec.path)) :]
        ax.plot(x, rec.actual, "o--", color="k", lw=1, ms=4, label="Actual")
        ax.plot(xx, rec.path, "v--", color="tab:blue", lw=1, ms=4, label=f"{label} forecast")
        if rec.cone is not None:
            ax.plot(
                xx,
                rec.cone.estimate,
                "s--",
                color="tab:green",
                lw=1,
                ms=4,
                label=f"MC-{label} forecast",
            )
            ax.fill_between(
                xx,
                rec.cone.lower,
                rec.cone.upper,
                color="tab:green",
                alpha=0.2,
                lw=0,
                label=f"{rec.cone.confidence:g} % confidence interval",
            )
        ax.axvline(len(rec.actual) - len(rec.path) + 1, color="tab:red", ls=":", lw=1)
        ax.set_title(f"Campaign {rec.campaign_id:g}", fontsize=10)
    axes[0, 0].set_ylabel("Fouling KPI / psi")
    axes[-1, 0].set_xlabel("Batches within campaign")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title or f"HX-{hx}: {label} five-step recursive forecast with Monte-Carlo cone")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_metric_boxplots(
    rmse_frame: DataFrame,
    pbias_frame: DataFrame,
    out_path: Path,
    *,
    pbias_label: str = "Percent bias / %",
    title: str = "",
) -> Path:
    """The paper's metric figure: RMSE box plots (left) and P-Bias box plots (right), one box per model.

    Matplotlib's box plot with the default 1.5 IQR whiskers, one box per column
    of the wide frames (same numbers as the research script's seaborn figure).
    """
    plt.style.use(STYLE)
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 8))
    for ax, frame, ylabel in (
        (axes[0], rmse_frame, "RMSE / psi"),
        (axes[1], pbias_frame, pbias_label),
    ):
        columns = [str(c) for c in frame.columns]
        ax.boxplot(
            [frame[c].dropna().to_numpy(dtype=float) for c in frame.columns], tick_labels=columns
        )
        ax.set_ylabel(ylabel)
    axes[1].axhline(y=0, ls="--", c="k", alpha=0.5)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


__all__ = [
    "CampaignPlot",
    "ForecastPlot",
    "plot_campaigns",
    "plot_forecast",
    "plot_forecast_grid",
    "plot_metric_boxplots",
]
