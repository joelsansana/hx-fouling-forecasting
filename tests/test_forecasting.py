"""Recursive forecasting: the one-step recursion by hand, Monte-Carlo cone, model builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from hxfouling.features import add_lags
from hxfouling.forecasting import (
    COVARIATE_COLUMNS,
    FoulingForecaster,
    make_predictor,
    origin_inputs,
)
from hxfouling.models import MODEL_REGISTRY, build_gpr, build_model, build_pls, build_svr
from hxfouling.schema import FEATURE_COLUMNS
from tests.conftest import FakeModel, FeatureBuilder


def _fake_forecaster(
    feature_frame: FeatureBuilder, weights_by_name: dict[str, float]
) -> tuple[FoulingForecaster, pd.DataFrame]:
    feats = add_lags(feature_frame(n_campaigns=4, n_batches=8, n_products=2, seed=1))
    n_products = int(feats["PRODUCT ID"].max())
    names = [f"onehot{i + 1}" for i in range(n_products)] + ["lag1", "lag2", *COVARIATE_COLUMNS]
    weights = np.array([weights_by_name.get(n, 0.0) for n in names])
    fc = FoulingForecaster("A")
    fc.fit(feats, model=FakeModel(weights))
    return fc, feats


def test_forecast_recursion_by_hand_on_a_linear_model(feature_frame: FeatureBuilder) -> None:
    """yhat = 1.0*[product 1] + 0.8*lag1 + 0.2*lag2 + 2.0*UA_avg(product) + 0.5 (via mass avg)."""
    fc, feats = _fake_forecaster(
        feature_frame,
        {"onehot1": 1.0, "lag1": 0.8, "lag2": 0.2, "Average UA": 2.0, "Total mass": 0.5},
    )
    # per-product training averages used by the recursion
    avg = feats.groupby("PRODUCT ID")[list(COVARIATE_COLUMNS)].mean()
    products = np.array([1.0, 2.0, 1.0])
    lag2, lag1 = 3.0, 4.0
    lags = pd.Series([lag2, lag1], index=[99.0, 100.0])
    path = fc.forecast(products, lags, origin_batch_id=100.0)

    expected = [lag1]
    y1, y2 = lag1, lag2
    for p in products:
        cov = avg.loc[p].to_numpy()
        onehot = 1.0 if p == 1.0 else 0.0
        yhat = onehot * 1.0 + 0.8 * y1 + 0.2 * y2 + 2.0 * cov[3] + 0.5 * cov[0]
        expected.append(yhat)
        y2, y1 = y1, yhat
    np.testing.assert_allclose(path, expected)
    assert path.shape == (4,)  # origin value + three steps
    assert path[0] == lag1


def test_forecast_uses_each_products_own_training_averages(feature_frame: FeatureBuilder) -> None:
    fc, feats = _fake_forecaster(feature_frame, {"Average UA": 1.0})
    avg = feats.groupby("PRODUCT ID")["Average UA"].mean()
    assert avg.loc[1.0] != avg.loc[2.0]
    lags = pd.Series([3.0, 4.0], index=[99.0, 100.0])
    p1 = fc.forecast(np.array([1.0]), lags, 100.0)[1]
    p2 = fc.forecast(np.array([2.0]), lags, 100.0)[1]
    assert p1 == pytest.approx(avg.loc[1.0])
    assert p2 == pytest.approx(avg.loc[2.0])


def test_forecast_output_is_flat_and_starts_with_the_origin_value(
    feature_frame: FeatureBuilder,
) -> None:
    fc, _ = _fake_forecaster(feature_frame, {"lag1": 1.0})
    lags = pd.Series([1.0, 2.0], index=[10.0, 11.0])
    path = fc.forecast(np.array([1.0, 2.0, 1.0, 2.0, 1.0]), lags, 11.0)
    assert path.ndim == 1 and len(path) == 6
    np.testing.assert_array_equal(path, np.full(6, 2.0))  # yhat = lag1 -> persistent path


def test_predict_is_one_step_ahead_using_actual_lags(feature_frame: FeatureBuilder) -> None:
    fc, feats = _fake_forecaster(feature_frame, {"lag1": 1.0})
    out = fc.predict(feats)
    assert out.shape == (len(feats),)
    np.testing.assert_allclose(out, feats["Mean dP_lag1"].to_numpy())


def test_make_predictor_layout(feature_frame: FeatureBuilder) -> None:
    feats = add_lags(feature_frame(n_campaigns=2, n_batches=6, n_products=3))
    from sklearn.preprocessing import OneHotEncoder

    enc = OneHotEncoder(sparse_output=False)
    x, y = make_predictor(feats, enc, fit=True)
    assert x.shape == (len(feats), 3 + 6)
    np.testing.assert_array_equal(y, feats["Mean dP"].to_numpy())
    np.testing.assert_array_equal(x[:, 3], feats["Mean dP_lag1"].to_numpy())
    np.testing.assert_array_equal(x[:, 4], feats["Mean dP_lag2"].to_numpy())
    np.testing.assert_array_equal(x[:, 5], feats["Total mass"].to_numpy())
    np.testing.assert_array_equal(x[:, 6], feats["Average Tin"].to_numpy())
    np.testing.assert_array_equal(x[:, 7], feats["Total heat"].to_numpy())
    np.testing.assert_array_equal(x[:, 8], feats["Average UA"].to_numpy())
    assert list(enc.categories_[0]) == [1.0, 2.0, 3.0]


def test_monte_carlo_cone_width_grows_with_horizon(feature_frame: FeatureBuilder) -> None:
    """Random-walk model (yhat = lag1 + noise): the cone must widen monotonically with the horizon."""
    fc, _ = _fake_forecaster(feature_frame, {"lag1": 1.0})
    # continuous residuals so the percentiles are not quantised by a discrete support
    fc.residuals_ = np.random.default_rng(1).uniform(-0.3, 0.3, size=500)
    lags = pd.Series([4.0, 5.0], index=[99.0, 100.0])
    products = np.array([1.0, 2.0] * 3)
    cone = fc.monte_carlo_forecast(
        products, lags, 100.0, runs=2000, confidence=95.0, random_state=0
    )
    width = cone.upper - cone.lower
    assert cone.estimate.shape == (7,)
    assert np.all(np.diff(width) > 0), width
    assert width[0] == 0.0  # the origin value is common to every run
    assert np.all(cone.lower <= cone.estimate) and np.all(cone.estimate <= cone.upper)
    np.testing.assert_allclose(cone.estimate[0], 5.0)
    # the expected sqrt(h) scaling of a random walk: width at step 4 ~ 2x width at step 1
    assert width[4] / width[1] == pytest.approx(2.0, rel=0.15)


def test_monte_carlo_is_reproducible_given_a_seed(feature_frame: FeatureBuilder) -> None:
    fc, _ = _fake_forecaster(feature_frame, {"lag1": 0.9, "lag2": 0.1})
    fc.residuals_ = np.linspace(-0.2, 0.2, 11)
    lags = pd.Series([4.0, 5.0], index=[99.0, 100.0])
    a = fc.monte_carlo_forecast(np.array([1.0, 1.0, 1.0]), lags, 100.0, runs=200, random_state=7)
    b = fc.monte_carlo_forecast(np.array([1.0, 1.0, 1.0]), lags, 100.0, runs=200, random_state=7)
    c = fc.monte_carlo_forecast(np.array([1.0, 1.0, 1.0]), lags, 100.0, runs=200, random_state=8)
    np.testing.assert_array_equal(a.estimate, b.estimate)
    assert not np.array_equal(a.estimate, c.estimate)


def test_fit_with_pls_grid_search_end_to_end(feature_frame: FeatureBuilder) -> None:
    feats = add_lags(feature_frame(n_campaigns=6, n_batches=10, n_products=2, seed=3))
    fc = FoulingForecaster("A", n_jobs=1)
    fc.fit(feats, model="pls")
    assert fc.model_ is not None and fc.cv_ is not None
    assert fc.cv_.best_params_["pls__n_components"] >= 1
    assert fc.rmse_cv_ >= 0
    assert fc.vip_ is not None and fc.vip_.shape == (feats["PRODUCT ID"].nunique() + 6,)
    assert set(fc.product_averages_) == {1.0, 2.0}
    assert set(fc.schedule_) == {1.0, 2.0}
    assert fc.residuals_.shape == (len(feats),)
    out = fc.predict(feats)
    assert out.shape == (len(feats),)
    assert np.isfinite(out).all()


@pytest.mark.filterwarnings(
    "ignore::sklearn.exceptions.ConvergenceWarning"
)  # tiny synthetic data: GPR length-scale hits its bound
def test_fit_with_svr_and_gpr_run(feature_frame: FeatureBuilder) -> None:
    feats = add_lags(feature_frame(n_campaigns=5, n_batches=8, n_products=2, seed=5))
    for name in ("svr", "gpr"):
        fc = FoulingForecaster("B")
        fc.fit(feats, model=name)
        assert fc.vip_ is None  # VIP is a PLS-only diagnostic
        assert np.isfinite(fc.predict(feats)).all()


def test_fit_rejects_unknown_model_name(feature_frame: FeatureBuilder) -> None:
    feats = add_lags(feature_frame(n_campaigns=2, n_batches=6))
    with pytest.raises(KeyError, match="MODEL_REGISTRY"):
        FoulingForecaster("A").fit(feats, model="nope")


def test_forecaster_records_the_train_label() -> None:
    assert FoulingForecaster("B").hx == "B"


def test_origin_inputs_schedule_and_lags_come_from_the_campaign_frame(
    feature_frame: FeatureBuilder,
) -> None:
    feats = add_lags(feature_frame(n_campaigns=3, n_batches=10, seed=2))
    camp = feats[feats["CAMPAIGN ID"] == 2.0]
    origin = float(camp.index[-6])
    products, lags = origin_inputs(camp, origin, horizon=5)
    assert float(camp.loc[origin, "Mean dP"]) == lags.iloc[-1]
    assert float(camp.loc[float(camp.index[-7]), "Mean dP"]) == lags.iloc[0]
    assert list(lags.index) == list(camp.index[-7:-5])
    np.testing.assert_array_equal(products, camp["PRODUCT ID"].to_numpy()[-5:])


# --------------------------------------------------------------------------- builders


@pytest.mark.parametrize("name", ["pls", "svr", "gpr"])
def test_builders_use_the_original_cv_setup(name: str) -> None:
    grid = build_model(name, n_features=12, n_jobs=1)
    assert isinstance(grid, GridSearchCV)
    assert isinstance(grid.cv, TimeSeriesSplit) and grid.cv.n_splits == 5
    assert grid.scoring == "neg_root_mean_squared_error"
    assert isinstance(
        grid.best_estimator_ if hasattr(grid, "best_estimator_") else grid.estimator, Pipeline
    )
    assert grid.estimator.steps[0][0] == "scaler"


def test_pls_grid_is_range_1_to_n_features_exclusive() -> None:
    grid = build_pls(12)
    assert list(grid.param_grid["pls__n_components"]) == list(range(1, 12))


def test_svr_grid_matches_original() -> None:
    grid = build_svr()
    assert grid.param_grid["svr__C"] == [0.1, 1, 10]
    assert grid.param_grid["svr__epsilon"] == [0.01, 0.1, 1, 100]
    assert grid.param_grid["svr__gamma"] == [0.001, 0.01, 0.1, 1]
    svr = grid.estimator.named_steps["svr"]
    assert svr.kernel == "rbf" and svr.cache_size == 1000


def test_gpr_grid_matches_original() -> None:
    grid = build_gpr()
    assert grid.param_grid["gpr__alpha"] == [0.01, 0.1, 1]
    kernel = grid.estimator.named_steps["gpr"].kernel
    assert "Matern" in str(kernel) and "2.5" in str(kernel) and "1.5" in str(kernel)


def test_registry_lists_the_three_models() -> None:
    assert set(MODEL_REGISTRY) == {"pls", "svr", "gpr"}
    assert MODEL_REGISTRY["pls"] is build_pls
    assert MODEL_REGISTRY["svr"] is build_svr
    assert MODEL_REGISTRY["gpr"] is build_gpr


def test_feature_column_contract_is_what_the_forecaster_expects() -> None:
    assert list(FEATURE_COLUMNS[:3]) == ["Mean dP", "Total mass", "Total heat"]
    assert COVARIATE_COLUMNS == ("Total mass", "Average Tin", "Total heat", "Average UA")
