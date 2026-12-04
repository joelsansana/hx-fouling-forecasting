"""Batch-level features: integrals, log-mean UA, ids, positions and within-campaign lags."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hxfouling.features import add_lags, batch_features
from hxfouling.schema import FEATURE_COLUMNS, Hx, col
from hxfouling.units import CP_WATER_KJ_PER_T_K


def _resampled_like(hx: Hx = "A") -> pd.DataFrame:
    """Three batches in two campaigns at a 10-minute cadence, with known values.

    Column set = the resampled frame produced by ``DataProcessor.preprocess``.
    """
    rows = []
    index = []
    ts = pd.Timestamp("2019-01-01 00:00:00")
    specs = [
        # batch id, campaign id, campaign batch #, product, n_rows, flow (t/h), cw flow (t/h), dp, in T, out T, cw in T, cw out T
        (10.0, 1.0, 1.0, 7.0, 3, 50.0, 8.0, 3.0, 70.0, 40.0, 15.0, 25.0),
        (11.0, 1.0, 2.0, 7.0, 2, 60.0, 8.0, 3.5, 72.0, 42.0, 15.0, 25.0),
        (12.0, 2.0, 1.0, 9.0, 4, 40.0, 9.0, 2.8, 68.0, 38.0, 14.0, 24.0),
    ]
    clock = 0
    for batch, camp, cbatch, product, n, flow, cwflow, dp, tin, tout, cwin, cwout in specs:
        for r in range(n):  # values vary row by row within a batch
            rows.append(
                {
                    "batch id": batch,
                    col(hx, "CW OUT T"): cwout + 0.4 * r,
                    col(hx, "CW IN T"): cwin + 0.1 * r,
                    col(hx, "CW FLOW"): cwflow + 0.3 * r,
                    col(hx, "OUT T"): tout + 0.5 * r,
                    col(hx, "IN P"): dp + 4.0,
                    col(hx, "OUT P"): 4.0,
                    col(hx, "DP"): dp + 0.02 * r,
                    col(hx, "PRODUCT ID"): product,
                    col(hx, "IN T"): tin + 0.3 * r,
                    col(hx, "FLOW"): flow + 4.0 * r,
                    col(hx, "campaign id"): camp,
                    col(hx, "campaign batch #"): cbatch,
                    col(hx, "DT CW"): (cwout - cwin) + 0.3 * r,
                    col(hx, "DT HX"): (tout - tin) + 0.2 * r,
                    "Active TSC": 0.5 * clock,
                    "batch time": 0.5 * clock,
                }
            )
            index.append(ts + pd.Timedelta(10 * clock, unit="min"))
            clock += 1
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index, name="TS"))


def test_batch_features_integrals_and_means_by_hand() -> None:
    df = _resampled_like("A")
    feats = batch_features(df, "A")
    assert list(feats.columns) == list(FEATURE_COLUMNS)
    assert feats.index.name == "batch id"
    assert list(feats.index) == [10.0, 11.0, 12.0]  # order of appearance
    assert all(dt == np.float64 for dt in feats.dtypes)

    b10 = df[df["batch id"] == 10.0]
    # Mean dP is the plain mean of DP over the batch.
    assert feats.loc[10.0, "Mean dP"] == pytest.approx(b10[col("A", "DP")].mean())
    # Total mass / heat are trapezoids with dx = 1 over the 10-minute rows.
    assert feats.loc[10.0, "Total mass"] == pytest.approx(
        np.trapezoid(b10[col("A", "FLOW")].to_numpy())
    )
    q = b10[col("A", "CW FLOW")] * CP_WATER_KJ_PER_T_K * b10[col("A", "DT CW")]
    assert feats.loc[10.0, "Total heat"] == pytest.approx(np.trapezoid(q.to_numpy()))
    # UA = Q / log-mean(dT2, dT1) per row, then averaged over the batch.
    dt1 = b10[col("A", "IN T")] - b10[col("A", "CW OUT T")]
    dt2 = b10[col("A", "OUT T")] - b10[col("A", "CW IN T")]
    dtml = (dt2 - dt1) / (np.log(dt2) - np.log(dt1))
    assert feats.loc[10.0, "Average UA"] == pytest.approx((q / dtml).mean())
    assert feats.loc[10.0, "Average UA"] > 0
    assert feats.loc[10.0, "Average Tin"] == pytest.approx(b10[col("A", "IN T")].mean())
    # ids / positions are maxima within the batch.
    assert feats.loc[10.0, "PRODUCT ID"] == 7.0
    assert feats.loc[10.0, "CAMPAIGN ID"] == 1.0
    assert feats.loc[10.0, "CAMPAIGN BATCH #"] == 1.0
    assert feats.loc[10.0, "POSITION"] == b10["Active TSC"].max()
    assert feats.loc[12.0, "CAMPAIGN ID"] == 2.0


def test_average_ua_is_mean_of_ratios_not_ratio_of_means() -> None:
    df = _resampled_like("A")
    feats = batch_features(df, "A")
    b10 = df[df["batch id"] == 10.0]
    q = (b10[col("A", "CW FLOW")] * CP_WATER_KJ_PER_T_K) * b10[col("A", "DT CW")]
    dt1 = b10[col("A", "IN T")] - b10[col("A", "CW OUT T")]
    dt2 = b10[col("A", "OUT T")] - b10[col("A", "CW IN T")]
    ua_rows = q / ((dt2 - dt1) / (np.log(dt2) - np.log(dt1)))
    ratio_of_means = q.mean() / (((dt2 - dt1) / (np.log(dt2) - np.log(dt1))).mean())
    assert feats.loc[10.0, "Average UA"] == pytest.approx(ua_rows.mean())
    assert feats.loc[10.0, "Average UA"] != pytest.approx(ratio_of_means)


def test_average_ua_skips_rows_with_non_positive_temperature_differences() -> None:
    df = _resampled_like("A")
    # Make one row of batch 10 physically impossible (CW hotter than the process inlet):
    # dT1 < 0 -> log of a negative number -> NaN UA, which the batch mean must skip.
    bad = df.index[1]
    df.loc[bad, col("A", "CW OUT T")] = 90.0
    df.loc[bad, col("A", "DT CW")] = 75.0
    feats = batch_features(df, "A")
    good = df[(df["batch id"] == 10.0) & (df.index != bad)]
    q = good[col("A", "CW FLOW")] * CP_WATER_KJ_PER_T_K * good[col("A", "DT CW")]
    dt1 = good[col("A", "IN T")] - good[col("A", "CW OUT T")]
    dt2 = good[col("A", "OUT T")] - good[col("A", "CW IN T")]
    assert feats.loc[10.0, "Average UA"] == pytest.approx(
        (q / ((dt2 - dt1) / (np.log(dt2) - np.log(dt1)))).mean()
    )


def test_batch_features_is_parameterised_by_train() -> None:
    a = batch_features(_resampled_like("A"), "A")
    b = batch_features(_resampled_like("B"), "B")
    pd.testing.assert_frame_equal(a, b)


def test_add_lags_shift_within_campaign_and_drop_first_rows() -> None:
    df = _resampled_like("A")
    feats = batch_features(df, "A")
    lagged = add_lags(feats, n_lags=2)
    # Column order: the nine base columns, then the lag1 block, then the lag2 block.
    # ``CAMPAIGN ID`` is the group key, so ``groupby(...).shift`` never returns it lagged.
    lag_block = ["Mean dP", "Total mass", "Total heat", "Average UA", "Average Tin", "POSITION"]
    expected = (
        list(FEATURE_COLUMNS) + [f"{c}_lag1" for c in lag_block] + [f"{c}_lag2" for c in lag_block]
    )
    assert list(lagged.columns) == expected
    assert not any(
        c.startswith(("PRODUCT ID_lag", "CAMPAIGN BATCH #_lag", "CAMPAIGN ID_lag"))
        for c in lagged.columns
    )
    # Campaign 1 has batches 10, 11 -> after dropping the first two rows only... none survive
    # with 2 lags; campaign 2 has one batch -> none survive. So the frame is empty here.
    assert len(lagged) == 0

    # A four-batch campaign by hand: the first two batches cannot carry two lags.
    rows = []
    for b in range(4):
        rows.append(
            {
                "Mean dP": 1.0 + b,
                "Total mass": 10.0 * (b + 1),
                "Total heat": 100.0 * (b + 1),
                "Average UA": 5.0,
                "Average Tin": 50.0 + b,
                "PRODUCT ID": 3.0 if b % 2 else 2.0,
                "CAMPAIGN ID": 1.0,
                "CAMPAIGN BATCH #": float(b + 1),
                "POSITION": 60.0 * (b + 1),
            }
        )
    camp = pd.DataFrame(rows, index=pd.Index([1.0, 2.0, 3.0, 4.0], name="batch id"))
    out = add_lags(camp, n_lags=2)
    assert list(out.index) == [3.0, 4.0]
    assert list(out["Mean dP_lag1"]) == [2.0, 3.0]  # previous batch
    assert list(out["Mean dP_lag2"]) == [1.0, 2.0]  # two batches before
    assert list(out["Total mass_lag2"]) == [10.0, 20.0]
    assert "CAMPAIGN ID_lag1" not in out.columns  # the group key is never lagged
    assert list(out["CAMPAIGN ID"]) == [1.0, 1.0]


def test_add_lags_never_cross_campaign_boundaries() -> None:
    rows = []
    ids = []
    batch = 1
    for camp in (1.0, 2.0):
        for b in range(3):
            rows.append(
                {
                    "Mean dP": camp * 10 + b,
                    "Total mass": 1.0,
                    "Total heat": 2.0,
                    "Average UA": 3.0,
                    "Average Tin": 4.0,
                    "PRODUCT ID": 1.0,
                    "CAMPAIGN ID": camp,
                    "CAMPAIGN BATCH #": float(b + 1),
                    "POSITION": 0.0,
                }
            )
            ids.append(float(batch))
            batch += 1
    feats = pd.DataFrame(rows, index=pd.Index(ids, name="batch id"))
    out = add_lags(feats, n_lags=1)
    # first batch of each campaign dropped; campaign 2's survivor must not see campaign 1
    assert list(out.index) == [2.0, 3.0, 5.0, 6.0]
    assert list(out["Mean dP_lag1"]) == [10.0, 11.0, 20.0, 21.0]
    assert add_lags(feats, n_lags=1).shape[1] == len(FEATURE_COLUMNS) + 6


def test_add_lags_with_one_lag_keeps_single_block() -> None:
    feats = batch_features(_resampled_like("A"), "A")
    out = add_lags(feats, n_lags=1)
    assert [c for c in out.columns if c.endswith("_lag1")] == [
        "Mean dP_lag1",
        "Total mass_lag1",
        "Total heat_lag1",
        "Average UA_lag1",
        "Average Tin_lag1",
        "POSITION_lag1",
    ]
    assert not any(c.endswith("_lag2") for c in out.columns)
