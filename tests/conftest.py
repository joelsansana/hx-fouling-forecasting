"""Shared fixtures and helpers for the hxfouling test suite."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # headless: tests only save figures

from hxfouling.schema import FEATURE_COLUMNS

FeatureBuilder = Callable[..., pd.DataFrame]


def build_feature_frame(
    n_campaigns: int = 4,
    n_batches: int = 8,
    n_products: int = 2,
    seed: int = 0,
    first_batch_id: int = 1,
) -> pd.DataFrame:
    """A batch-level feature frame with the production column set and float64 ids.

    ``Mean dP`` carries a linear within-campaign trend plus a product offset so a
    model has something to learn; ids are small integers (1..n) stored as floats
    exactly like the real artefacts.
    """
    rng = np.random.default_rng(seed)
    offset = rng.uniform(-0.3, 0.3, size=n_products + 1)
    rows: list[tuple[Any, ...]] = []
    batch = first_batch_id
    for campaign in range(1, n_campaigns + 1):
        for b in range(1, n_batches + 1):
            product = float(rng.integers(1, n_products + 1))
            rows.append(
                (
                    batch,
                    3.0 + 0.12 * b + offset[int(product)] + rng.normal(0, 0.05),
                    float(rng.uniform(100.0, 200.0)),
                    float(rng.uniform(1.0e6, 2.0e6)),
                    float(rng.uniform(1.0e5, 2.0e5)),
                    float(rng.uniform(65.0, 75.0)),
                    product,
                    float(campaign),
                    float(b),
                    float(b * 120),
                )
            )
            batch += 1
    index = pd.Index([r[0] for r in rows], name="batch id", dtype=float)
    return pd.DataFrame(
        [r[1:] for r in rows], columns=list(FEATURE_COLUMNS), index=index, dtype=float
    )


@pytest.fixture
def feature_frame() -> FeatureBuilder:
    return build_feature_frame


class FakeModel:
    """A linear stand-in for a fitted scikit-learn pipeline: ``predict(X) = X @ w``."""

    def __init__(self, weights: np.ndarray) -> None:
        self.weights = np.asarray(weights, dtype=float)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float) @ self.weights
