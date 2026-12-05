"""Learners the hybrid strategies add to the Phase 1 model builders.

Same cross-validation as :mod:`hxfouling.models` (``TimeSeriesSplit(5)``,
negative RMSE) and the same PLS / GPR grids; two grids are the hybrid
scripts' own:

* ``mlp``  — ``MLPRegressor(solver="adam", batch_size=32, max_iter=500)`` over
  one hidden layer of ``range(ceil((n+1)/2), n+1)`` (the scripts' ``Nh``:
  ``np.arange((n + 1) / 2, n + 1).astype(int)``) and the three activations.
* ``svr``  — the *serial* script's SVR grid, which is coarser than the
  forecasting grid (``epsilon ∈ {0.1, 1, 100}``, ``gamma ∈ {0.01, 0.1, 1}``).

The MLP is seeded (the scripts left it to the global RNG).
"""

from __future__ import annotations

from typing import Final

import numpy as np
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from hxfouling.models import CV_SPLITS, SCORING, build_gpr, build_pls

MLP_HIDDEN_FRACTION: Final = 0.5


def hidden_layer_sizes(n_features: int) -> list[int]:
    """The scripts' ``Nh``: every width from half the inputs (rounded down) to all of them."""
    return np.arange((n_features + 1) * MLP_HIDDEN_FRACTION, n_features + 1).astype(int).tolist()


def build_mlp(n_features: int, *, n_jobs: int = 1, random_state: int = 0) -> GridSearchCV:
    """One-hidden-layer MLP grid over its width and activation (seeded)."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(solver="adam", batch_size=32, max_iter=500, random_state=random_state),
            ),
        ]
    )
    return GridSearchCV(
        estimator=pipeline,
        param_grid={
            "mlp__hidden_layer_sizes": hidden_layer_sizes(n_features),
            "mlp__activation": ["logistic", "tanh", "relu"],
        },
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),
        scoring=SCORING,
        n_jobs=n_jobs,
    )


def build_svr_hybrid(*, n_jobs: int = 1) -> GridSearchCV:
    """RBF SVR with the serial script's (coarser) grid."""
    pipeline = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", cache_size=1000))])
    return GridSearchCV(
        estimator=pipeline,
        param_grid={
            "svr__C": [0.1, 1, 10],
            "svr__gamma": [0.01, 0.1, 1],
            "svr__epsilon": [0.1, 1, 100],
        },
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),
        scoring=SCORING,
        n_jobs=n_jobs,
    )


__all__ = ["build_gpr", "build_mlp", "build_pls", "build_svr_hybrid", "hidden_layer_sizes"]
