"""Chronological split and forecast-origin regressions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from experiments.forecast_chronological import (
    BASELINE,
    BATCH_TIME,
    NO_SCHEDULE,
    SCHEDULE_COLUMNS,
    WITH_SCHEDULE,
    as_of_schedule,
    backtest,
    campaign_cv,
    chronological_split,
    prepare_schedules,
    score,
    training_rows,
)

from hxfouling.schema import (
    BATCH_ID,
    CAMPAIGN_BATCH,
    CAMPAIGN_ID,
    COVARIATE_COLUMNS,
    PRODUCT_ID,
    TARGET,
)


@pytest.fixture
def inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    idx = pd.Index(range(1, 49), name=BATCH_ID)
    pos = np.tile(np.arange(1, 13), 4)
    product = np.tile([1.0, 2.0], 24)
    frame = pd.DataFrame(
        {
            CAMPAIGN_ID: np.repeat([91, 4, 17, 3], 12),
            CAMPAIGN_BATCH: pos,
            PRODUCT_ID: product,
            TARGET: 2 + 0.1 * pos + 0.3 * product + rng.normal(0, 0.02, len(idx)),
            **{col: rng.uniform(1, 2, len(idx)) for col in COVARIATE_COLUMNS},
        },
        index=idx,
    )
    times = pd.DataFrame(
        {
            BATCH_ID: idx,
            BATCH_TIME: pd.date_range("2020-01-01", periods=len(idx), freq="h", tz="UTC"),
        }
    )
    issued = times.loc[times[BATCH_ID].eq(38), BATCH_TIME].iloc[0]
    # One known origin; later schedule revision must never be selected.
    rows = [(38, issued, h, 1 + h % 2) for h in range(1, 6)]
    rows += [(38, issued + pd.Timedelta(minutes=1), h, 1) for h in range(1, 6)]
    return frame, times, pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def run(
    features: pd.DataFrame, times: pd.DataFrame, schedule: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    return backtest("A", features, times, schedule, models=["pls"], test_frac=0.25, n_jobs=1)


def test_cutoff_and_campaign_folds(inputs) -> None:
    features, times, _ = inputs
    train, test = chronological_split(
        features.sample(frac=1, random_state=0), times.sample(frac=1, random_state=1), 0.25
    )
    assert train[CAMPAIGN_ID].unique().tolist() == [91, 4, 17]
    assert test[CAMPAIGN_ID].unique().tolist() == [3]
    assert train[BATCH_TIME].max() < test[BATCH_TIME].min()
    fitted = training_rows(train)
    for earlier, later in campaign_cv(fitted):
        assert fitted.iloc[earlier][BATCH_TIME].max() < fitted.iloc[later][BATCH_TIME].min()
        assert set(fitted.iloc[earlier][CAMPAIGN_ID]).isdisjoint(fitted.iloc[later][CAMPAIGN_ID])

    bad = features.copy()
    bad.loc[39, CAMPAIGN_ID] = 17
    with pytest.raises(ValueError, match="interleave"):
        chronological_split(bad, times, 0.25)
    with pytest.raises(ValueError, match="unique availability"):
        chronological_split(features, times.iloc[:-1], 0.25)


def test_latest_incomplete_schedule_is_not_backfilled(inputs) -> None:
    _, times, schedule = inputs
    cutoff = times.loc[times[BATCH_ID].eq(38), BATCH_TIME].iloc[0]
    prepared = prepare_schedules(schedule)
    known, issued, status = as_of_schedule(prepared[38], cutoff)
    assert (known, issued, status) == ([2, 1, 2, 1, 2], cutoff, "ok")
    revised = schedule.iloc[:6].copy()
    assert as_of_schedule(prepare_schedules(revised)[38], cutoff + pd.Timedelta(minutes=1)) == (
        None,
        cutoff + pd.Timedelta(minutes=1),
        "incomplete_snapshot",
    )
    assert (
        as_of_schedule(prepared[38], cutoff - pd.Timedelta(seconds=1))[2]
        == "missing_as_of_snapshot"
    )


def test_cancelled_snapshot_falls_back_to_no_schedule(inputs) -> None:
    features, times, schedule = inputs
    cutoff = times.loc[times[BATCH_ID].eq(38), BATCH_TIME].item()
    schedule = schedule.copy()
    schedule.loc[schedule["issued_at"].eq(cutoff), "issued_at"] = cutoff - pd.Timedelta(minutes=1)
    cancellation = pd.DataFrame([(38, cutoff, None, None)], columns=SCHEDULE_COLUMNS)
    schedule = pd.concat([schedule, cancellation], ignore_index=True)

    predictions, audit, _ = run(features, times, schedule)
    origin = audit.loc[audit["origin_batch_id"].eq(38)].iloc[0]
    assert origin["schedule_status"] == "cancelled_snapshot"
    assert origin["schedule_issued_at"] == cutoff
    assert set(predictions.loc[predictions["origin_batch_id"].eq(38), "scenario"]) == {NO_SCHEDULE}

    # A revision issued after the origin cannot hide the cancellation, but
    # it can reinstate the plan when evaluated at a later cutoff.
    snapshots = prepare_schedules(schedule)[38]
    assert as_of_schedule(snapshots, cutoff - pd.Timedelta(seconds=1))[2] == "ok"
    assert as_of_schedule(snapshots, cutoff + pd.Timedelta(minutes=1))[2] == "ok"


def test_cancellation_cannot_share_a_snapshot_with_planned_steps(inputs) -> None:
    _, _, schedule = inputs
    cancellation = pd.DataFrame(
        [(38, schedule["issued_at"].iloc[0], None, None)], columns=SCHEDULE_COLUMNS
    )
    with pytest.raises(ValueError, match="cancellation cannot share a snapshot"):
        prepare_schedules(pd.concat([schedule, cancellation], ignore_index=True))


def test_future_actuals_and_products_do_not_change_forecast(inputs) -> None:
    features, times, schedule = inputs
    orig, _, meta = run(features, times, schedule)
    mutated = features.copy()
    mutated.loc[39:, TARGET] += 100
    mutated.loc[39:, PRODUCT_ID] = 9999
    mutated.loc[39:, list(COVARIATE_COLUMNS)] = -100
    changed, _, changed_meta = run(mutated, times, schedule)
    assert meta == changed_meta
    a = orig.loc[orig["origin_batch_id"].eq(38)].reset_index(drop=True)
    b = changed.loc[changed["origin_batch_id"].eq(38)].reset_index(drop=True)
    assert set(a["scenario"]) == {NO_SCHEDULE, WITH_SCHEDULE}
    pd.testing.assert_frame_equal(a.drop(columns="actual_psi"), b.drop(columns="actual_psi"))
    assert np.allclose(b["actual_psi"] - a["actual_psi"], 100)
    assert a.loc[
        a["scenario"].eq(WITH_SCHEDULE) & a["model"].eq("pls"), "product_input"
    ].tolist() == [2, 1, 2, 1, 2]


def test_cohorts_and_missing_batch_handling(inputs) -> None:
    features, times, schedule = inputs
    predictions, audit, _ = run(features, times, schedule)
    metrics = score(predictions)
    h5 = metrics.loc[metrics["horizon"].eq(5) & metrics["model"].eq(BASELINE)]
    matched = h5.loc[h5["cohort"].eq("matched_schedule_origins")]
    assert matched["n_origins"].tolist() == [1, 1]
    assert matched["rmse_psi"].nunique() == 1
    assert (
        h5.loc[h5["cohort"].eq("available") & h5["scenario"].eq(NO_SCHEDULE), "n_origins"].item()
        == 6
    )
    assert (
        audit.loc[audit["origin_batch_id"].eq(43), "schedule_status"].item() == "missing_snapshot"
    )
    gapped, audit, _ = run(features.drop(index=39), times, None)
    assert set(gapped["scenario"]) == {NO_SCHEDULE}
    assert set(score(gapped)["cohort"]) == {"available"}
    assert (
        audit.loc[audit["origin_batch_id"].eq(38), "status"].item()
        == "missing_consecutive_followup"
    )
