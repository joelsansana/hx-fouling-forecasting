"""PCA / clustering diagnostics (``diagnostics.py`` as code); umap behind the ``diagnostics`` extra."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from hxfouling import diagnostics as diag
from hxfouling.plotting import plot_dendrogram, plot_loadings, plot_scores, plot_scree


def _latent_matrix(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(n, 3))
    mixing = rng.uniform(-1.0, 1.0, size=(3, 8))
    noise = rng.normal(scale=0.05, size=(n, 8))
    return pd.DataFrame(
        factors @ mixing + noise, columns=[f"var{i}" for i in range(8)], index=pd.RangeIndex(n)
    )


def test_pca_recovers_the_latent_factors() -> None:
    matrix = _latent_matrix()
    z, scaler = diag.scale(matrix)
    assert z.shape == matrix.shape and scaler.mean_.shape == (8,)
    fitted = diag.pca(z, n_components=5)
    scree = diag.scree(fitted)
    assert list(scree.columns) == ["eigenvalue", "variance_pct", "cumulative_pct"]
    assert len(scree) == 5 and scree.index[0] == 1 and scree.index.name == "pc"
    assert scree["cumulative_pct"].iloc[2] > 90.0  # three latent factors explain almost everything
    assert fitted.components_.shape == (5, 8)
    assert (np.diff(scree["cumulative_pct"].to_numpy()) > 0).all()
    scores = diag.scores(fitted, z)
    assert scores.shape == (300, 5)


def test_agglomerative_separates_three_blobs_and_the_linkage_is_ward() -> None:
    rng = np.random.default_rng(1)
    blobs = np.vstack(
        [
            rng.normal(center, 0.2, size=(40, 4))
            for center in ((0.0, 0.0, 0.0, 0.0), (8.0, 8.0, 0.0, 0.0), (0.0, 8.0, 8.0, 8.0))
        ]
    )
    truth = np.repeat([0, 1, 2], 40)
    linkage = diag.ward_linkage(blobs)
    assert linkage.shape == (119, 4)
    labels = diag.agglomerative(blobs, n_clusters=3)
    assert labels.shape == (120,) and adjusted_rand_score(truth, labels) == 1.0
    labels_full = diag.agglomerative(blobs, n_clusters=None)
    assert set(labels_full) <= set(range(120))  # no truncation: one cluster per distinct height


def test_report_summarises_variance_and_clusters() -> None:
    matrix = _latent_matrix(n=120, seed=2)
    report = diag.diagnostics_report(matrix, n_clusters=3)
    assert report["n_rows"] == 120 and report["n_variables"] == 8
    assert len(report["labels"]) == 120 and set(report["labels"]) <= {0, 1, 2}
    assert 0.0 < report["variance_explained_pct"][0] <= 100.0
    assert report["scree"]["cumulative_pct"].iloc[-1] > 99.0  # five of eight components
    full = diag.diagnostics_report(matrix, n_components=None)
    assert full["scree"]["cumulative_pct"].iloc[-1] == pytest.approx(100.0, abs=1e-6)


def test_umap_is_imported_lazily_with_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    matrix = _latent_matrix(n=60)
    monkeypatch.setitem(sys.modules, "umap", None)
    with pytest.raises(ImportError, match="diagnostics"):
        diag.umap_embedding(diag.scale(matrix)[0])


def test_umap_runs_when_the_extra_is_installed() -> None:
    pytest.importorskip("umap")
    matrix = _latent_matrix(n=60)
    embedding = diag.umap_embedding(diag.scale(matrix)[0], n_components=2, random_state=0)
    assert embedding.shape == (60, 2) and np.isfinite(embedding).all()


def test_diagnostic_plots_write_pngs(tmp_path: Path) -> None:
    matrix = _latent_matrix(n=80)
    report = diag.diagnostics_report(matrix, n_clusters=3)
    assert plot_scree(report["scree"], tmp_path / "scree.png").exists()
    assert plot_loadings(
        list(matrix.columns), report["pca"].components_, tmp_path / "loadings.png"
    ).exists()
    assert plot_scores(report["scores"], report["labels"], tmp_path / "scores.png").exists()
    assert plot_dendrogram(report["linkage"], tmp_path / "dendrogram.png").exists()
