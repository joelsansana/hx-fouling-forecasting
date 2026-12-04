"""Plotting helpers write figures headlessly; a few error branches are exercised here too."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hxfouling import io as hxio
from hxfouling.features import add_lags
from hxfouling.forecasting import ForecastCone, FoulingForecaster, origin_inputs
from hxfouling.plotting import CampaignPlot, plot_campaigns, plot_forecast
from hxfouling.processing import DataProcessor
from hxfouling.synthetic import make_synthetic_raw
from tests.conftest import FakeModel, build_feature_frame


def test_plot_forecast_and_campaigns_write_pngs(tmp_path: Path) -> None:
    x = np.arange(1.0, 13.0)
    cone = ForecastCone(estimate=x[6:] + 0.1, upper=x[6:] + 0.5, lower=x[6:] - 0.5, confidence=95.0)
    out = plot_forecast("A", 3.0, x, x * 1.1, x[6], x[7:], x[6:] * 1.05, cone, tmp_path / "f.png")
    assert out.exists() and out.stat().st_size > 0
    rows = [CampaignPlot(campaign_id=float(i + 1), actual=x, prediction=x * 0.9) for i in range(3)]
    out2 = plot_campaigns("B", rows, tmp_path / "c.png")
    assert out2.exists() and out2.stat().st_size > 0
    out3 = plot_forecast("A", 1.0, x, x, x[6], x[7:], x[6:], None, tmp_path / "g.png", title="t")
    assert out3.exists()


def test_io_missing_file_and_parquet_roundtrip_with_index(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        hxio.load_raw_csv(tmp_path / "nope.csv", "A")
    feats = build_feature_frame(n_campaigns=2, n_batches=4)
    p = hxio.to_parquet(feats, tmp_path / "a" / "b" / "f.parquet")
    back = hxio.read_parquet(p)
    pd.testing.assert_frame_equal(back, feats)
    with pytest.raises(FileNotFoundError):
        hxio.read_parquet(tmp_path / "nope.parquet")


def test_fit_accepts_mapping_lags_and_predict_before_fit_raises() -> None:
    feats = add_lags(build_feature_frame(n_campaigns=3, n_batches=8, n_products=2))
    fc = FoulingForecaster("A")
    with pytest.raises(RuntimeError, match="fit"):
        fc.predict(feats)
    n_products = int(feats["PRODUCT ID"].max())
    weights = np.zeros(n_products + 6)
    weights[n_products] = 1.0
    fc.fit(feats, model=FakeModel(weights))
    path = fc.forecast(np.array([1.0, 2.0]), {100.0: 3.0, 101.0: 4.0}, origin_batch_id=101.0)
    np.testing.assert_array_equal(path, [4.0, 4.0, 4.0])
    with pytest.raises(ValueError, match="oldest first"):
        fc.forecast(np.array([1.0]), pd.Series([4.0, 3.0], index=[101.0, 100.0]), 101.0)
    with pytest.raises(ValueError, match="unknown categories"):  # product never seen in training
        fc.forecast(np.array([99.0]), pd.Series([3.0, 4.0], index=[100.0, 101.0]), 101.0)
    with pytest.raises(ValueError, match="runs"):
        fc.monte_carlo_forecast(
            np.array([1.0]), pd.Series([3.0, 4.0], index=[100.0, 101.0]), 101.0, runs=0
        )
    with pytest.raises(ValueError, match="confidence"):
        fc.monte_carlo_forecast(
            np.array([1.0]), pd.Series([3.0, 4.0], index=[100.0, 101.0]), 101.0, confidence=100.0
        )


def test_origin_inputs_validates_origin_and_history() -> None:
    feats = add_lags(build_feature_frame(n_campaigns=2, n_batches=8))
    camp = feats[feats["CAMPAIGN ID"] == 1.0]
    with pytest.raises(ValueError, match="not in the campaign"):
        origin_inputs(camp, 999.0)
    with pytest.raises(ValueError, match="two batches"):
        origin_inputs(camp.iloc[[0]], float(camp.index[0]))


def test_processing_clean_frame_requires_preprocess() -> None:
    proc = DataProcessor(
        make_synthetic_raw("A", seed=0, n_campaigns=1, n_batches=2, batch_minutes=(30, 30)), "A"
    )
    with pytest.raises(RuntimeError, match="preprocess"):
        proc.clean_frame()


def test_add_lags_rejects_zero_lags() -> None:
    with pytest.raises(ValueError, match="n_lags"):
        add_lags(build_feature_frame(n_campaigns=1, n_batches=3), n_lags=0)


def test_split_rejects_bad_fraction() -> None:
    from hxfouling.splitting import split_campaigns

    with pytest.raises(ValueError, match="test_frac"):
        split_campaigns(build_feature_frame(n_campaigns=2, n_batches=4), test_frac=1.5)


def test_mechanistic_rejects_short_parameter_vector() -> None:
    from hxfouling.mechanistic import hx_pressure

    with pytest.raises(ValueError, match="yf"):
        hx_pressure([1.0, 2.0], [1e-6])


def test_synthetic_rejects_non_positive_sizes() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        make_synthetic_raw("A", n_campaigns=0)


def test_guard_without_batch_ids_column_raises() -> None:
    from hxfouling.guard import check_origin

    with pytest.raises(ValueError, match="batch ids"):
        check_origin(pd.DataFrame({"x": [1.0]}), 1.0)


def test_features_on_empty_frame() -> None:
    from hxfouling.features import batch_features
    from hxfouling.schema import FEATURE_COLUMNS, clean_columns

    empty = pd.DataFrame(columns=clean_columns("A"))
    out = batch_features(empty, "A")
    assert out.empty and list(out.columns) == list(FEATURE_COLUMNS)
