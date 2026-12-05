"""Forecast accuracy metrics: RMSE and percent bias.

Two P-Bias definitions live here on purpose:

* :func:`pbias` is the correct percent bias ``100 * Σ(pred - actual) / Σ actual``
  with the prediction flattened first.  It is the default everywhere.
* :func:`pbias_script` is the research script's P-Bias for a given model,
  reproduced on the prediction *as that model returned it*.  PLS returned an
  ``(n, 1)`` prediction, so the script's ``pred - actual`` broadcast against
  the ``(n,)`` actuals to ``(n, n)`` (every prediction met every actual) and
  the PLS P-Bias came out ``n`` times too large — the paper's PLS box plot is
  affected.  SVR and GPR returned flat arrays and the same expression gave
  the correct value.  It exists only to reproduce the paper's figure for
  reference (``--legacy-pbias``) and is documented in ``docs/known-issues.md``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import root_mean_squared_error


def _flat(values: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(values, dtype=float).reshape(-1)


def rmse(prediction: ArrayLike, actual: ArrayLike) -> float:
    """Root mean squared error of two equal-length sequences."""
    return float(root_mean_squared_error(_flat(actual), _flat(prediction)))


def pbias(prediction: ArrayLike, actual: ArrayLike) -> float:
    """Percent bias, ``100 * Σ(pred - actual) / Σ actual`` (prediction flattened)."""
    pred = _flat(prediction)
    act = _flat(actual)
    return float(100.0 * np.sum(pred - act) / np.sum(act))


def script_prediction(model: str, prediction: ArrayLike) -> NDArray[np.float64]:
    """The prediction in the shape the research pipeline returned it: ``(n, 1)`` for PLS, flat otherwise."""
    pred = np.asarray(prediction, dtype=float)
    return pred.reshape(-1, 1) if model.lower() == "pls" else pred.reshape(-1)


def pbias_script(model: str, prediction: ArrayLike, actual: ArrayLike) -> float:
    """The research script's P-Bias for ``model`` (shape-dependent; ``n`` times too large for PLS)."""
    pred = script_prediction(model, prediction)
    act = _flat(actual)
    return float(100.0 * np.sum(pred - act) / np.sum(act))


def pbias_legacy_broadcast(prediction: ArrayLike, actual: ArrayLike) -> float:
    """The research script's expression on a ``(n, 1)`` prediction: broadcasts to ``(n, n)``, ``n`` times too large."""
    column = np.asarray(prediction, dtype=float).reshape(-1, 1)
    act = _flat(actual)
    return float(100.0 * np.sum(column - act) / np.sum(act))


__all__ = ["pbias", "pbias_legacy_broadcast", "pbias_script", "rmse", "script_prediction"]
