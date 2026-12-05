"""PCA / clustering diagnostics of a feature matrix — ``diagnostics.py`` as code, without its hard-wired files.

The research script standardised a feature matrix (the batch features plus an
external functional-data summary workbook), ran a PCA with a scree plot,
loadings and score plots, projected the rows with UMAP and cut a Ward
dendrogram into clusters.  Here every step is a function on a matrix you pass
in; the proprietary workbook is not needed (``diagnostics_report`` accepts extra
columns to append to the batch features).

**UMAP is an optional dependency.**  This module imports it lazily and raises a
clear :class:`ImportError` when the ``diagnostics`` extra is not installed:

    uv sync --extra diagnostics        # or: pip install "hxfouling[diagnostics]"

The PCA and clustering paths need nothing beyond the core dependencies.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pandas import DataFrame
from scipy.cluster import hierarchy
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

EXTRA_NAME: Final = "diagnostics"
INSTALL_HINT: Final = (
    "umap-learn is not installed; install the 'diagnostics' extra "
    '(uv sync --extra diagnostics, or pip install "hxfouling[diagnostics]")'
)
DEFAULT_N_CLUSTERS: Final = 3
DEFAULT_N_COMPONENTS: Final = 5


def _import_umap() -> Any:
    try:
        from umap import UMAP
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(INSTALL_HINT) from exc
    return UMAP


def scale(matrix: DataFrame) -> tuple[NDArray[np.float64], StandardScaler]:
    """Standardise every column (mean 0, unit variance); returns ``(Z, scaler)``."""
    scaler = StandardScaler().fit(matrix.to_numpy(dtype=float))
    z: NDArray[np.float64] = scaler.transform(matrix.to_numpy(dtype=float))
    return z, scaler


def pca(z: ArrayLike, *, n_components: int | None = DEFAULT_N_COMPONENTS) -> PCA:
    """Fit a PCA on a standardised matrix."""
    return PCA(n_components=n_components).fit(np.asarray(z, dtype=float))


def scree(fitted: PCA) -> DataFrame:
    """Eigenvalues, variance percentage and cumulative percentage per component (index ``pc`` from 1)."""
    return pd.DataFrame(
        {
            "eigenvalue": fitted.explained_variance_,
            "variance_pct": fitted.explained_variance_ratio_ * 100.0,
            "cumulative_pct": np.cumsum(fitted.explained_variance_ratio_ * 100.0),
        },
        index=pd.Index(np.arange(1, fitted.n_components_ + 1), name="pc"),
    )


def scores(fitted: PCA, z: ArrayLike) -> NDArray[np.float64]:
    """Principal-component scores of the rows."""
    return np.asarray(fitted.transform(np.asarray(z, dtype=float)), dtype=float)


def ward_linkage(z: ArrayLike) -> NDArray[np.float64]:
    """Ward linkage of the rows (scipy's ``(n - 1, 4)`` matrix)."""
    return np.asarray(hierarchy.linkage(np.asarray(z, dtype=float), method="ward"), dtype=float)


def agglomerative(z: ArrayLike, *, n_clusters: int | None = DEFAULT_N_CLUSTERS) -> NDArray[np.intp]:
    """Ward agglomerative clustering; ``n_clusters=None`` keeps every leaf (distance threshold 0)."""
    model = (
        AgglomerativeClustering(n_clusters=None, distance_threshold=0.0, linkage="ward")
        if n_clusters is None
        else AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    )
    return np.asarray(model.fit_predict(np.asarray(z, dtype=float))).astype(np.intp)


def umap_embedding(
    z: ArrayLike, *, n_components: int = 2, random_state: int = 0, **kwargs: Any
) -> NDArray[np.float64]:
    """UMAP embedding of the rows (needs the ``diagnostics`` extra)."""
    umap_cls = _import_umap()
    reducer = umap_cls(n_components=n_components, random_state=random_state, **kwargs)
    embedding: NDArray[np.float64] = reducer.fit_transform(np.asarray(z, dtype=float))
    return embedding


def diagnostics_report(
    matrix: DataFrame,
    *,
    n_clusters: int | None = DEFAULT_N_CLUSTERS,
    n_components: int | None = DEFAULT_N_COMPONENTS,
) -> dict[str, Any]:
    """Run the PCA / clustering path on a feature matrix and return every intermediate result."""
    z, scaler = scale(matrix)
    fitted = pca(z, n_components=n_components)
    link = ward_linkage(z)
    return {
        "n_rows": len(matrix),
        "n_variables": int(matrix.shape[1]),
        "columns": [str(c) for c in matrix.columns],
        "scaler": scaler,
        "z": z,
        "pca": fitted,
        "scree": scree(fitted),
        "scores": scores(fitted, z),
        "linkage": link,
        "labels": agglomerative(z, n_clusters=n_clusters),
        "variance_explained_pct": (fitted.explained_variance_ratio_ * 100.0).tolist(),
    }


__all__ = [
    "DEFAULT_N_CLUSTERS",
    "DEFAULT_N_COMPONENTS",
    "EXTRA_NAME",
    "INSTALL_HINT",
    "agglomerative",
    "diagnostics_report",
    "pca",
    "scale",
    "scores",
    "scree",
    "umap_embedding",
    "ward_linkage",
]
