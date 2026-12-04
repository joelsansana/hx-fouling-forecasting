"""Model builders: the three data-driven learners with the research grids.

Each builder returns a ``GridSearchCV`` over a ``StandardScaler`` pipeline with
``TimeSeriesSplit(5)`` and negative RMSE scoring — unchanged from the research
code.  ``MODEL_REGISTRY`` dispatches by name; ``vip_scores`` port the PLS
variable-importance diagnostic.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

CV_SPLITS: Final = 5
SCORING: Final = "neg_root_mean_squared_error"


def _grid(pipeline: Pipeline, param_grid: dict[str, list[Any]], n_jobs: int) -> GridSearchCV:
    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),
        scoring=SCORING,
        n_jobs=n_jobs,
    )


def build_pls(n_features: int, *, n_jobs: int = 1) -> GridSearchCV:
    """Partial least squares; ``n_components`` searched over ``range(1, n_features)``."""
    pipeline = Pipeline([("scaler", StandardScaler()), ("pls", PLSRegression())])
    return _grid(pipeline, {"pls__n_components": list(range(1, n_features))}, n_jobs)


def build_svr(*, n_jobs: int = 1) -> GridSearchCV:
    """RBF support-vector regression with the original ``C`` / ``epsilon`` / ``gamma`` grid."""
    pipeline = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", cache_size=1000))])
    return _grid(
        pipeline,
        {
            "svr__C": [0.1, 1, 10],
            "svr__epsilon": [0.01, 0.1, 1, 100],
            "svr__gamma": [0.001, 0.01, 0.1, 1],
        },
        n_jobs,
    )


def build_gpr(*, n_jobs: int = 1) -> GridSearchCV:
    """Gaussian-process regression, Matern(5/2) + Matern(3/2) kernel, ``alpha`` grid."""
    kernel = Matern(nu=5 / 2) + Matern(nu=3 / 2)
    pipeline = Pipeline(
        [("scaler", StandardScaler()), ("gpr", GaussianProcessRegressor(kernel=kernel))]
    )
    return _grid(pipeline, {"gpr__alpha": [0.01, 0.1, 1]}, n_jobs)


MODEL_REGISTRY: Final[dict[str, Callable[..., Any]]] = {
    "pls": build_pls,
    "svr": build_svr,
    "gpr": build_gpr,
}


def build_model(name: str, *, n_features: int, n_jobs: int = 1) -> GridSearchCV:
    """Build the grid search registered under ``name`` (``pls`` needs the predictor width)."""
    try:
        factory = MODEL_REGISTRY[name]
    except KeyError as exc:
        msg = f"unknown model {name!r}; MODEL_REGISTRY has {sorted(MODEL_REGISTRY)}"
        raise KeyError(msg) from exc
    if name == "pls":
        return factory(n_features, n_jobs=n_jobs)
    return factory(n_jobs=n_jobs)


def vip_scores(pls: Any, x: np.ndarray) -> np.ndarray:
    """Variable importance in projection for a fitted ``PLSRegression`` (one target)."""
    t = pls.x_scores_
    w = pls.x_weights_
    q = pls.y_loadings_
    _, p = x.shape
    _, h = t.shape
    vips = np.zeros((p,))
    s = np.diag(t.T @ t @ q.T @ q).reshape(h, -1)
    total_s = np.sum(s)
    for i in range(p):
        weight = np.array([(w[i, j] / np.linalg.norm(w[:, j])) ** 2 for j in range(h)])
        # ``s.T @ weight`` is a 1-element array; numpy >= 2 refuses to store it in a scalar slot.
        vips[i] = np.sqrt(p * (s.T @ weight)[0] / total_s)
    return vips
