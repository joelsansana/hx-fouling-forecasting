"""Figures for the CLI: actual vs forecast with the Monte-Carlo cone.

Importing this module imports matplotlib; the CLI selects the ``Agg`` backend
before importing it so nothing needs a display.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from hxfouling.forecasting import ForecastCone
from hxfouling.schema import Hx

STYLE: str = "seaborn-v0_8-whitegrid"


@dataclass(frozen=True)
class CampaignPlot:
    """One test campaign's actual and one-step-predicted KPI (batch order)."""

    campaign_id: float
    actual: NDArray[np.float64]
    prediction: NDArray[np.float64]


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


__all__ = ["CampaignPlot", "plot_campaigns", "plot_forecast"]
