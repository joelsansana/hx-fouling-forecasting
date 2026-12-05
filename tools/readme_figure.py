#!/usr/bin/env python
"""Generate the README figure from synthetic data: the fouling KPI over campaigns, and a forecast with its cone.

Usage (from the repository root):

    uv run python tools/readme_figure.py [docs/figures/synthetic_overview.png]

Left: the KPI (mean dP per batch) rising within every campaign and resetting at
every cleaning.  Right: a five-step recursive forecast from one origin with its
Monte-Carlo cone.  No plant data are involved.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from hxfouling.forecasting import FoulingForecaster, origin_inputs
from hxfouling.pipeline import synthetic_pipeline
from hxfouling.schema import CAMPAIGN_ID, TARGET
from hxfouling.splitting import split_campaigns

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/figures/synthetic_overview.png")
HORIZON = 5


def main() -> int:
    frames = synthetic_pipeline("A", seed=0, n_campaigns=8, n_batches=20, n_products=4)
    train, test, test_ids = split_campaigns(frames.lagged, 0.3, 42)
    fc = FoulingForecaster("A").fit(train, "pls")
    campaign = test[test[CAMPAIGN_ID] == test_ids[0]].sort_index()
    origin = float(campaign.index[-(HORIZON + 1)])
    products, lags = origin_inputs(campaign, origin, HORIZON)
    path = fc.forecast(products, lags, origin)
    cone = fc.monte_carlo_forecast(products, lags, origin, runs=1000, random_state=0)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(13, 4.8))
    cmap = plt.get_cmap("viridis")
    for i, (_, sub) in enumerate(frames.features.groupby(CAMPAIGN_ID, sort=False)):
        axes[0].plot(np.arange(1, len(sub) + 1), sub[TARGET], "-", lw=1.2, color=cmap(i / 7))
    axes[0].set_xlabel("Batch within campaign")
    axes[0].set_ylabel("Fouling KPI (mean dP) / psi")
    axes[0].set_title("The KPI rises within a campaign and resets at every cleaning", fontsize=10)

    ax = axes[1]
    x = np.arange(1, len(campaign) + 1)
    xx = x[-(HORIZON + 1) :]
    ax.plot(x, campaign[TARGET], "o--", color="k", lw=1, ms=4, label="Actual")
    ax.plot(xx, path, "v-", color="tab:blue", lw=1.5, ms=5, label="Recursive 5-step forecast")
    ax.plot(xx, cone.estimate, "s--", color="tab:green", lw=1, ms=4, label="Monte-Carlo median")
    ax.fill_between(
        xx, cone.lower, cone.upper, color="tab:green", alpha=0.2, lw=0, label="Monte-Carlo cone"
    )
    ax.axvline(x[-(HORIZON + 1)], color="tab:red", ls=":", lw=1)
    ax.annotate(
        "origin", (x[-(HORIZON + 1)], ax.get_ylim()[0]), color="tab:red", fontsize=9, ha="right"
    )
    ax.set_xlabel("Batch within campaign")
    ax.set_ylabel("Fouling KPI (mean dP) / psi")
    ax.set_title("From one origin, the model is rolled forward five batches", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
