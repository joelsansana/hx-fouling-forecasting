"""PLS prediction cone (``pls_cone.py`` as code) on synthetic data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hxfouling.cones import PLSPredictionCone, pls_prediction_cone
from hxfouling.forecasting import FoulingForecaster, origin_inputs
from hxfouling.pipeline import synthetic_pipeline
from hxfouling.plotting import plot_pls_cone
from hxfouling.schema import CAMPAIGN_ID
from hxfouling.splitting import split_campaigns


def _fitted(seed: int = 0):
    frames = synthetic_pipeline("A", seed=seed, n_campaigns=6, n_batches=12, n_products=3)
    train, test, _ = split_campaigns(frames.lagged)
    fc = FoulingForecaster("A").fit(train, "pls")
    campaign = test[test[CAMPAIGN_ID] == test[CAMPAIGN_ID].iloc[0]]
    return fc, campaign


def test_pls_cone_anchors_at_the_predicted_origin_and_brackets_the_median() -> None:
    fc, campaign = _fitted()
    origin = float(campaign.index[-6])
    cone = pls_prediction_cone(fc, campaign, origin, horizon=5, runs=300, random_state=0)
    assert isinstance(cone, PLSPredictionCone) and len(cone) == 6
    assert cone.origin_batch_id == origin
    np.testing.assert_array_equal(cone.batch_ids, campaign.index.to_numpy(dtype=float))
    np.testing.assert_array_equal(cone.horizon_batch_ids, campaign.index.to_numpy(dtype=float)[-5:])
    # one-step predictions on every row up to and including the origin (the script's y_pred2)
    np.testing.assert_allclose(cone.one_step, fc.predict(campaign.loc[campaign.index <= origin]))
    # the band is anchored at the *predicted* value at the origin (the script's y_pred2[-1])
    assert cone.estimate[0] == pytest.approx(cone.one_step[-1])
    assert cone.upper[0] == pytest.approx(cone.one_step[-1])
    assert cone.lower[0] == pytest.approx(cone.one_step[-1])
    assert np.all(cone.lower <= cone.estimate) and np.all(cone.estimate <= cone.upper)
    assert cone.paths.shape == (300, 5)
    assert cone.width[-1] > cone.width[1]


def test_pls_cone_percentiles_match_the_paths() -> None:
    fc, campaign = _fitted(seed=3)
    origin = float(campaign.index[-6])
    cone = pls_prediction_cone(
        fc, campaign, origin, horizon=5, runs=200, confidence=95.0, random_state=5
    )
    np.testing.assert_array_equal(cone.estimate[1:], np.median(cone.paths, axis=0))
    np.testing.assert_array_equal(cone.upper[1:], np.percentile(cone.paths, 95.0, axis=0))
    np.testing.assert_array_equal(cone.lower[1:], np.percentile(cone.paths, 5.0, axis=0))
    assert cone.confidence == 95.0


def test_pls_cone_is_reproducible_and_rejects_short_campaigns() -> None:
    fc, campaign = _fitted()
    origin = float(campaign.index[-6])
    a = pls_prediction_cone(fc, campaign, origin, runs=100, random_state=1)
    b = pls_prediction_cone(fc, campaign, origin, runs=100, random_state=1)
    np.testing.assert_array_equal(a.paths, b.paths)
    with pytest.raises(ValueError, match="forecast needs"):
        pls_prediction_cone(fc, campaign.head(5), float(campaign.head(5).index[-1]))
    with pytest.raises(ValueError, match="runs"):
        pls_prediction_cone(fc, campaign, origin, runs=0)


def test_simulate_paths_is_what_the_cone_summarises() -> None:
    fc, campaign = _fitted()
    origin = float(campaign.index[-6])
    products, lags = origin_inputs(campaign, origin, 5)
    paths = fc.simulate_paths(products, lags, origin, runs=150, random_state=2)
    cone = fc.monte_carlo_forecast(products, lags, origin, runs=150, random_state=2)
    assert paths.shape == (150, 6)
    np.testing.assert_array_equal(paths[:, 0], cone.estimate[0] * np.ones(150))
    np.testing.assert_array_equal(cone.estimate, np.median(paths, axis=0))
    np.testing.assert_array_equal(cone.upper, np.percentile(paths, 95.0, axis=0))


def test_pls_cone_plot_writes_png(tmp_path: Path) -> None:
    fc, campaign = _fitted()
    origin = float(campaign.index[-6])
    cone = pls_prediction_cone(fc, campaign, origin, runs=50, random_state=0)
    out = plot_pls_cone(cone, tmp_path / "cone.png", title="synthetic")
    assert out.exists() and out.stat().st_size > 0
