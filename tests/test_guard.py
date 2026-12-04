"""Forecast-origin guard (ruling R7).

The env var ``HXF_DISABLE_GUARD=1`` is honoured ONLY so that this file can prove
the guard is live: with the variable set, the ``raises`` tests below FAIL.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hxfouling.features import add_lags
from hxfouling.forecasting import FoulingForecaster, origin_inputs
from hxfouling.guard import ENV_DISABLE_GUARD, FutureDataError, check_origin
from tests.conftest import FakeModel, FeatureBuilder


def _lagged(feature_frame: FeatureBuilder, **kwargs: int) -> pd.DataFrame:
    return add_lags(feature_frame(**kwargs))


def _fitted_fake(feature_frame: FeatureBuilder) -> tuple[FoulingForecaster, np.ndarray]:
    """A forecaster driven by a hand-written linear model: yhat = 0.9*lag1 + 0.1*lag2."""
    feats = _lagged(feature_frame, n_campaigns=4, n_batches=8)
    n_products = int(feats["PRODUCT ID"].max())
    weights = np.zeros(n_products + 6)
    weights[n_products] = 0.9
    weights[n_products + 1] = 0.1
    fc = FoulingForecaster("A")
    fc.fit(feats, model=FakeModel(weights))
    return fc, weights


def test_check_origin_passes_when_no_row_after_origin(feature_frame: FeatureBuilder) -> None:
    feats = _lagged(feature_frame, n_campaigns=3, n_batches=6)
    origin = float(feats.index[len(feats) // 2])
    assert check_origin(feats.loc[feats.index <= origin], origin) is None


def test_check_origin_raises_when_future_rows_are_present(feature_frame: FeatureBuilder) -> None:
    feats = _lagged(feature_frame, n_campaigns=3, n_batches=6)
    origin = float(feats.index[len(feats) // 2])
    assert (feats.index > origin).any()
    with pytest.raises(FutureDataError, match=str(origin)):
        check_origin(feats, origin)


def test_check_origin_counts_offending_rows_in_message(feature_frame: FeatureBuilder) -> None:
    feats = _lagged(feature_frame, n_campaigns=3, n_batches=6)
    origin = float(feats.index[3])
    n_future = int((feats.index > origin).sum())
    with pytest.raises(FutureDataError) as exc:
        check_origin(feats, origin)
    assert str(n_future) in str(exc.value)


def test_check_origin_reads_a_batch_id_column_when_the_index_is_not_the_id(
    feature_frame: FeatureBuilder,
) -> None:
    feats = _lagged(feature_frame, n_campaigns=3, n_batches=6).reset_index()
    origin = float(feats["batch id"].iloc[3])
    with pytest.raises(FutureDataError):
        check_origin(feats, origin)


def test_guard_can_be_disabled_through_environment_variable(
    feature_frame: FeatureBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    feats = _lagged(feature_frame, n_campaigns=3, n_batches=6)
    origin = float(feats.index[2])
    monkeypatch.setenv(ENV_DISABLE_GUARD, "1")
    assert check_origin(feats, origin) is None  # would raise otherwise


def test_env_var_name_is_stable() -> None:
    assert ENV_DISABLE_GUARD == "HXF_DISABLE_GUARD"
    assert issubclass(FutureDataError, ValueError)


def test_forecast_rejects_lags_that_reach_past_the_origin(feature_frame: FeatureBuilder) -> None:
    """Passes normally; FAILS under HXF_DISABLE_GUARD=1 (no exception is raised then)."""
    fc, _ = _fitted_fake(feature_frame)
    products = np.array([1.0, 2.0, 1.0])
    contaminated = pd.Series([4.0, 4.5], index=[100.0, 101.0])  # newest lag is AFTER the origin
    with pytest.raises(FutureDataError):
        fc.forecast(products, contaminated, 100.0)


def test_forecast_accepts_lags_ending_at_the_origin(feature_frame: FeatureBuilder) -> None:
    fc, _ = _fitted_fake(feature_frame)
    lags = pd.Series([3.0, 4.0], index=[99.0, 100.0])
    path = fc.forecast(np.array([1.0, 2.0]), lags, 100.0)
    assert path[0] == 4.0
    assert len(path) == 3


def test_forecast_rejects_lags_without_batch_ids_when_guard_is_on(
    feature_frame: FeatureBuilder,
) -> None:
    fc, _ = _fitted_fake(feature_frame)
    with pytest.raises(ValueError, match="batch id"):
        fc.forecast(np.array([1.0, 2.0]), np.array([3.0, 4.0]), 100.0)


def test_forecast_rejects_lags_whose_last_row_is_not_the_origin(
    feature_frame: FeatureBuilder,
) -> None:
    fc, _ = _fitted_fake(feature_frame)
    stale = pd.Series([3.0, 4.0], index=[98.0, 99.0])  # newest lag is BEFORE the origin
    with pytest.raises(ValueError, match="origin"):
        fc.forecast(np.array([1.0, 2.0]), stale, 100.0)


def test_forecast_rejects_more_than_two_lags(feature_frame: FeatureBuilder) -> None:
    fc, _ = _fitted_fake(feature_frame)
    three = pd.Series([2.0, 3.0, 4.0], index=[98.0, 99.0, 100.0])
    with pytest.raises(ValueError, match="two"):
        fc.forecast(np.array([1.0, 2.0]), three, 100.0)


def test_plain_sequence_lags_are_accepted_only_with_guard_disabled(
    feature_frame: FeatureBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    fc, _ = _fitted_fake(feature_frame)
    monkeypatch.setenv(ENV_DISABLE_GUARD, "1")
    path = fc.forecast(np.array([1.0, 2.0]), np.array([3.0, 4.0]), 100.0)
    assert path[0] == 4.0


def test_origin_inputs_returns_guard_safe_products_and_lags(feature_frame: FeatureBuilder) -> None:
    feats = _lagged(feature_frame, n_campaigns=2, n_batches=10)  # 8 rows survive two lags
    camp = feats[feats["CAMPAIGN ID"] == 1.0]
    origin = float(camp.index[-6])
    products, lags = origin_inputs(camp, origin, horizon=5)
    assert len(products) == 5
    assert list(lags.index) == list(camp.index[-7:-5])
    assert float(lags.index[-1]) == origin
    np.testing.assert_array_equal(products, camp["PRODUCT ID"].to_numpy()[-5:])
