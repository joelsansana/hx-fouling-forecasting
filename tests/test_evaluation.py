"""Metrics and the per-campaign evaluation shared by the experiment runners and notebooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hxfouling.evaluation import (
    boxplot_frames,
    evaluate_forecaster,
    fit_and_evaluate,
    results_to_frame,
)
from hxfouling.experiment import pbias_axis_label, run_forecasting_experiment
from hxfouling.forecasting import FoulingForecaster
from hxfouling.metrics import pbias, pbias_legacy_broadcast, pbias_script, rmse
from hxfouling.pipeline import synthetic_pipeline
from hxfouling.splitting import split_campaigns


def test_pbias_correct_versus_the_script_broadcast() -> None:
    actual = np.array([5.0, 6.0, 7.0])
    column = np.array([[5.5], [6.0], [7.5]])  # PLS-style (n, 1) prediction
    correct = pbias(column, actual)
    legacy = pbias_legacy_broadcast(column, actual)
    assert correct == pytest.approx(100.0 * 1.0 / 18.0)
    # (n, 1) - (n,) broadcasts to (n, n): every prediction meets every actual -> n times too large
    assert legacy == pytest.approx(3 * correct)
    # the script's expression depends on the shape the model returned: inflated for PLS only
    flat = column.reshape(-1)
    assert pbias_script("pls", flat, actual) == pytest.approx(legacy)
    assert pbias_script("svr", flat, actual) == pytest.approx(correct)
    assert pbias_script("gpr", flat, actual) == pytest.approx(correct)
    assert pbias(flat, actual) == pytest.approx(correct)
    assert rmse(np.array([1.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(np.sqrt(2.0))


def _small_synthetic():
    return synthetic_pipeline("A", seed=0, n_campaigns=6, n_batches=12, n_products=3)


def test_evaluate_forecaster_scores_each_test_campaign_in_frame_order() -> None:
    frames = _small_synthetic()
    train, test, _ = split_campaigns(frames.lagged, 0.3, 42)
    fc = FoulingForecaster("A").fit(train, "pls")
    evaluation = evaluate_forecaster(
        fc, test, model="pls", horizon=5, mc_runs=50, confidence=95.0, seed=0
    )
    assert [r.campaign for r in evaluation.results] == test["CAMPAIGN ID"].unique().tolist()
    assert evaluation.skipped == []
    for r in evaluation.results:
        assert len(r.path) == 6 and len(r.cone) == 6  # origin + five steps
        assert len(r.prediction) == len(r.actual) == r.n_batches
        assert r.metrics["rmse_pred"] > 0.0 and np.isfinite(r.metrics["pbias_pred"])
        assert r.metrics["pbias_pred_script"] == pytest.approx(
            r.n_batches * r.metrics["pbias_pred"]
        )
        assert r.path[0] == pytest.approx(r.actual[-6])
    frame = results_to_frame(evaluation.results)
    assert list(frame["campaign"]) == test["CAMPAIGN ID"].unique().tolist()
    for column in (
        "rmse_pred",
        "pbias_pred",
        "pbias_pred_script",
        "rmse_fc",
        "pbias_fc",
        "rmse_mc",
        "pbias_mc",
        "cone_width_mean",
    ):
        assert column in frame and np.isfinite(frame[column]).all()


def test_evaluate_forecaster_skips_campaigns_too_short_for_a_forecast() -> None:
    frames = _small_synthetic()
    train, test, _ = split_campaigns(frames.lagged, 0.3, 42)
    fc = FoulingForecaster("A").fit(train, "pls")
    first = test["CAMPAIGN ID"].iloc[0]
    short = test[test["CAMPAIGN ID"] == first].head(5)  # 5 rows: fewer than horizon + 2 = 7
    rest = test[test["CAMPAIGN ID"] != first]
    evaluation = evaluate_forecaster(
        fc, pd.concat((short, rest)), model="pls", horizon=5, mc_runs=10, confidence=95.0, seed=0
    )
    assert evaluation.skipped == [first]
    assert first not in [r.campaign for r in evaluation.results]


def test_boxplot_frames_have_the_scripts_column_layout() -> None:
    frames = _small_synthetic()
    train, test, _ = split_campaigns(frames.lagged, 0.3, 42)
    by_model = fit_and_evaluate(
        train,
        test,
        ["pls", "svr", "gpr"],
        hx="A",
        horizon=5,
        mc_runs=20,
        confidence=95.0,
        seed=0,
    )
    frames_out = boxplot_frames(by_model)
    assert list(frames_out["rmse_pred"].columns) == ["PLS", "SVR", "GPR"]
    assert list(frames_out["pbias_pred"].columns) == ["PLS", "SVR", "GPR"]
    assert list(frames_out["rmse_fc"].columns) == [
        "PLS",
        "MC-PLS",
        "SVR",
        "MC-SVR",
        "GPR",
        "MC-GPR",
    ]
    n_campaigns = test["CAMPAIGN ID"].nunique()
    assert all(len(f) == n_campaigns for f in frames_out.values())
    assert np.isfinite(frames_out["rmse_pred"].to_numpy()).all()


def test_run_forecasting_experiment_writes_metrics_and_figures(tmp_path: Path) -> None:
    frames = _small_synthetic()
    train, test, _ = split_campaigns(frames.lagged, 0.3, 42)
    out = tmp_path / "exp"
    frame = run_forecasting_experiment(
        train, test, ["pls"], out_dir=out, hx="A", horizon=5, mc_runs=20, seed=0
    )
    written = pd.read_csv(out / "metrics.csv")
    pd.testing.assert_frame_equal(written, frame, check_dtype=False)
    figures = sorted(p.name for p in (out / "figures").glob("*.png"))
    assert figures == [
        "metrics_forecasting.png",
        "metrics_prediction.png",
        "pls_forecast.png",
        "pls_prediction.png",
    ]
    assert (out / "summary.md").exists()
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "correct" in text and "legacy" not in text.split("P-Bias")[1].split("\n")[0]


def test_legacy_pbias_flag_is_labelled(tmp_path: Path) -> None:
    frames = _small_synthetic()
    train, test, _ = split_campaigns(frames.lagged, 0.3, 42)
    out = tmp_path / "legacy"
    frame = run_forecasting_experiment(
        train, test, ["pls"], out_dir=out, hx="A", horizon=5, mc_runs=10, seed=0, legacy_pbias=True
    )
    # the metrics keep both columns; the flag only changes what the figures show
    assert {"pbias_pred", "pbias_pred_script"} <= set(frame.columns)
    assert "legacy" in pbias_axis_label(legacy=True)
    assert "legacy" not in pbias_axis_label(legacy=False)
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "legacy" in summary and "inflated" in summary
