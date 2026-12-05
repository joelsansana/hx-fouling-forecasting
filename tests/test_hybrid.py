"""Hybrid strategies: the shared split and parameter fit, the five variants on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hxfouling.hybrid import (
    HYBRID_VARIANTS,
    Competitive,
    Serial,
    build_hybrid,
    fit_campaign_parameters,
    fit_hx_parameters,
    repeated_cv,
    split_hybrid,
)
from hxfouling.mechanistic import hx_pressure
from hxfouling.metrics import rmse
from hxfouling.pipeline import synthetic_feature_frames
from hxfouling.schema import BATCH_ID, CAMPAIGN_ID, TARGET, col
from hxfouling.splitting import draw_test_campaigns
from hxfouling.synthetic import PLANTED_HX_PARAMETERS


def test_parameter_fit_recovers_the_planted_fouling_coefficient() -> None:
    rng = np.random.default_rng(0)
    flows = 55.0 + rng.normal(0.0, 1.5, size=400)
    planted = hx_pressure(flows, PLANTED_HX_PARAMETERS)[0]
    noisy = planted + rng.normal(0.0, 1e-3 * planted.std(), size=planted.size)
    yf, rho = fit_campaign_parameters(flows, noisy)
    assert yf == pytest.approx(PLANTED_HX_PARAMETERS[0], rel=0.02)
    assert rho == pytest.approx(PLANTED_HX_PARAMETERS[1], rel=0.02)
    # the campaign-mean fit on the synthetic stand-in recovers it as well (the
    # per-product offsets blur ``yf`` a little; ``rho`` is sharply identified)
    frames = synthetic_feature_frames("A", seed=1, n_campaigns=4, n_batches=20, n_products=3)
    params = fit_hx_parameters(frames.resampled, "A")
    assert params[0] == pytest.approx(PLANTED_HX_PARAMETERS[0], rel=0.1)
    assert params[1] == pytest.approx(PLANTED_HX_PARAMETERS[1], rel=0.05)


def test_split_hybrid_draws_from_the_resampled_frame_and_applies_to_both_frames() -> None:
    frames = synthetic_feature_frames("B", seed=0, n_campaigns=6, n_batches=10, n_products=3)
    campaign_col = col("B", "campaign id")
    ids = frames.resampled[campaign_col].unique()
    train, test, test_ids = split_hybrid(frames, test_frac=0.2, seed=3)
    assert len(test_ids) == round(float(np.max(ids)) * 0.2)
    np.testing.assert_array_equal(test_ids, draw_test_campaigns(ids, 0.2, 3))  # the shared core
    assert set(test.resampled[campaign_col]) == set(test_ids) == set(test.lagged[CAMPAIGN_ID])
    assert not set(train.resampled[campaign_col]) & set(test_ids)
    assert set(test.lagged.index) <= set(
        test.resampled[BATCH_ID]
    )  # every modelled batch has samples
    assert train.hx == test.hx == "B"


@pytest.mark.parametrize("variant", sorted(HYBRID_VARIANTS))
def test_each_strategy_fits_and_beats_the_constant_baseline(variant: str) -> None:
    frames = synthetic_feature_frames("A", seed=0, n_campaigns=6, n_batches=12, n_products=3)
    train, test, _ = split_hybrid(frames, test_frac=0.2, seed=0)
    strategy = build_hybrid(variant, "A", random_state=0).fit(train)
    assert strategy.name == variant
    preds = strategy.predict(test)
    actual = test.lagged[TARGET].to_numpy(dtype=float)
    constant = rmse(np.full_like(actual, train.lagged[TARGET].mean()), actual)
    assert set(preds.outputs) == set(strategy.outputs)
    for name, values in preds.outputs.items():
        assert values.shape == actual.shape, name
        assert np.isfinite(values).all(), name
    # the data-driven reference models and every hybrid output beat the constant baseline
    assert preds.rmse("PLS") < constant
    for name in strategy.outputs:
        if name.startswith(("Hybrid", "Mechanistic+")):
            assert preds.rmse(name) < constant, name
    assert preds.rmse_by_output().keys() == set(strategy.outputs)


def test_mechanistic_output_is_the_batch_mean_of_the_planted_core() -> None:
    from hxfouling.hybrid import batch_means
    from hxfouling.hybrid.base import campaigns, lagged_campaign, resampled_campaign
    from hxfouling.hybrid.parameters import simulate_campaign

    frames = synthetic_feature_frames("A", seed=2, n_campaigns=5, n_batches=20, n_products=2)
    train, test, _ = split_hybrid(frames, test_frac=0.2, seed=0)
    strategy = Serial("A").fit(train)
    preds = strategy.predict(test)
    # truth: batch means of the core the generator planted, over the modelled batches
    truth = np.concatenate(
        [
            batch_means(
                simulate_campaign(resampled_campaign(test, c), PLANTED_HX_PARAMETERS, "A")[0],
                resampled_campaign(test, c)[BATCH_ID],
                lagged_campaign(test, c).index,
            )
            for c in campaigns(test)
        ]
    )
    np.testing.assert_allclose(preds.outputs["Mechanistic"], truth, rtol=0.05)


def test_competitive_weight_lies_in_the_unit_interval() -> None:
    frames = synthetic_feature_frames("A", seed=0, n_campaigns=6, n_batches=12, n_products=3)
    train, _, _ = split_hybrid(frames, test_frac=0.2, seed=0)
    strategy = Competitive("A").fit(train)
    assert 0.0 <= float(np.ravel(strategy.weight_)[0]) <= 1.0


def test_repeated_cv_is_reproducible_and_honours_n_jobs() -> None:
    frames = synthetic_feature_frames("A", seed=0, n_campaigns=6, n_batches=10, n_products=2)
    a = repeated_cv("serial", frames, repeats=2, seed=0)
    b = repeated_cv("serial", frames, repeats=2, seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == list(Serial.outputs) and len(a) == 2
    assert np.isfinite(a.to_numpy()).all()
    c = repeated_cv("serial", frames, repeats=2, seed=0, n_jobs=2)
    pd.testing.assert_frame_equal(a, c)
    with pytest.raises(KeyError, match="unknown hybrid"):
        build_hybrid("nope", "A")
