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
from scipy.cluster import hierarchy

from hxfouling.schema import Hx

if (
    TYPE_CHECKING
):  # type-hint only: plotting must not pull the model modules (and their extras) at import
    from hxfouling.cones import PLSPredictionCone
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


def plot_rmse_boxplot(frame: DataFrame, out_path: Path, *, title: str = "") -> Path:
    """One RMSE box per column of a wide frame (the hybrid scripts' ``RMSE_hybrid_model_*.png``)."""
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(max(6.0, 1.6 * frame.shape[1]), 8))
    ax.boxplot(
        [frame[c].dropna().to_numpy(dtype=float) for c in frame.columns],
        tick_labels=[str(c) for c in frame.columns],
    )
    ax.set_ylabel("RMSE prediction test")
    ax.tick_params(axis="x", labelsize=11)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pls_cone(
    cone: PLSPredictionCone, out_path: Path, *, title: str = "", max_paths: int = 500
) -> Path:
    """Two panels like ``pls_cone.py``: actual / one-step / cone, and the MC paths over the horizon."""
    plt.style.use(STYLE)
    x = np.arange(1, len(cone.actual) + 1)
    h = cone.horizon
    xx = x[-(h + 1) :]
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(x, cone.actual, "k", lw=1.5, label="Actual")
    ax.plot(x[:-h], cone.one_step, "b--o", lw=1, ms=4, label="Prediction")
    ax.plot(xx[1:], cone.estimate[1:], "r--o", lw=1, ms=4, label="Forecasting")
    ax.fill_between(
        xx, cone.lower, cone.upper, color="r", alpha=0.25, lw=0, label=f"{cone.confidence:g} % band"
    )
    ax.set_xlabel("Batches within campaign")
    ax.set_ylabel("Fouling KPI / psi")
    ax.legend(fontsize=9)
    ax = axes[1]
    shown = cone.paths[:max_paths]
    ax.plot(xx[1:], shown.T, "--", lw=0.5, alpha=0.4)
    ax.plot(xx[1:], cone.actual[-h:], "k", lw=2.5, label="Actual")
    ax.set_xlabel("Batches forecasted")
    ax.set_ylabel("Fouling KPI / psi")
    ax.set_title(f"{shown.shape[0]} of {cone.paths.shape[0]} MC paths", fontsize=10)
    ax.legend(fontsize=9)
    fig.suptitle(title or f"PLS prediction cone from batch {cone.origin_batch_id:g}")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_scree(scree: DataFrame, out_path: Path, *, title: str = "") -> Path:
    """Eigenvalues with the Kaiser line (left) and cumulative variance percentage (right)."""
    plt.style.use(STYLE)
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(11, 4.5))
    pcs = scree.index.to_numpy()
    axes[0].plot(pcs, scree["eigenvalue"].to_numpy(dtype=float), "-o", label="Eigenvalues")
    axes[0].hlines(1.0, pcs[0], pcs[-1] + 1, linestyles="dashed", colors="k")
    axes[0].set_xlabel("PC number")
    axes[0].set_ylabel("Eigenvalues")
    axes[0].legend()
    axes[1].plot(
        pcs,
        scree["cumulative_pct"].to_numpy(dtype=float),
        "-o",
        color="orange",
        label="Cumulative variance %",
    )
    axes[1].set_xlabel("PC number")
    axes[1].set_ylabel("Variance / %")
    axes[1].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_loadings(
    columns: list[str], components: NDArray[np.float64], out_path: Path, *, n_components: int = 3
) -> Path:
    """Bar chart of the first ``n_components`` loadings (one panel each)."""
    plt.style.use(STYLE)
    n = max(1, min(n_components, components.shape[0]))
    fig, axes = plt.subplots(nrows=1, ncols=n, figsize=(5 * n, 4.5), squeeze=False)
    positions = np.arange(len(columns))
    for i, ax in enumerate(axes.ravel()):
        ax.bar(positions, components[i])
        ax.hlines(0, -1, len(columns), linestyles="dashed", colors="k")
        ax.set_xticks(positions)
        ax.set_xticklabels(columns, rotation=90, fontsize=8)
        ax.set_ylabel(f"Loadings PC{i + 1}")
        ax.set_xlabel("Variables")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_scores(
    scores: NDArray[np.float64],
    labels: NDArray[np.float64] | None,
    out_path: Path,
    *,
    labels_name: str = "cluster",
) -> Path:
    """Score plots of the first three components against each other, coloured by cluster label."""
    plt.style.use(STYLE)
    pairs = [(0, 1), (0, 2), (1, 2)]
    n = max(1, min(3, scores.shape[1]))
    pairs = pairs[:n] if n >= 2 else [(0, 0)]
    fig, axes = plt.subplots(
        nrows=1, ncols=len(pairs), figsize=(5 * len(pairs), 4.5), squeeze=False
    )
    for ax, (i, j) in zip(axes.ravel(), pairs, strict=False):
        scatter = ax.scatter(scores[:, i], scores[:, j], c=labels, cmap="tab10", s=14, alpha=0.8)
        ax.set_xlabel(f"PC{i + 1}")
        ax.set_ylabel(f"PC{j + 1}")
        if labels is not None:
            legend = ax.legend(*scatter.legend_elements(), title=labels_name, fontsize=8)
            ax.add_artist(legend)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_dendrogram(linkage: NDArray[np.float64], out_path: Path, *, title: str = "") -> Path:
    """Ward dendrogram of the rows (labels omitted; colours below 70 % of the maximum height)."""
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(13, 5))
    hierarchy.dendrogram(
        linkage, ax=ax, color_threshold=0.7 * float(linkage[:, 2].max()), no_labels=True
    )
    ax.set_title(title or "Hierarchical clustering (Ward)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


__all__ = [
    "CampaignPlot",
    "ForecastPlot",
    "plot_campaigns",
    "plot_dendrogram",
    "plot_forecast",
    "plot_forecast_grid",
    "plot_loadings",
    "plot_metric_boxplots",
    "plot_pls_cone",
    "plot_rmse_boxplot",
    "plot_scores",
    "plot_scree",
]
