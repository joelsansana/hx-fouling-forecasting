#!/usr/bin/env python
"""Chronological, fixed-origin pressure-drop backtest; leaves the legacy experiment unchanged."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from hxfouling import io as hxio
from hxfouling.config import load_config
from hxfouling.forecasting import FoulingForecaster
from hxfouling.metrics import pbias, rmse
from hxfouling.models import MODEL_REGISTRY
from hxfouling.pipeline import run_pipeline
from hxfouling.schema import (
    BATCH_ID,
    CAMPAIGN_BATCH,
    CAMPAIGN_ID,
    COVARIATE_COLUMNS,
    LAG_TARGET_COLUMNS,
    PRODUCT_ID,
    TARGET,
    Hx,
)
from hxfouling.synthetic import make_synthetic_raw

HORIZON = 5
BATCH_TIME = "available_at"
SCHEDULE_COLUMNS = ["origin_batch_id", "issued_at", "horizon", "product_id"]
NO_SCHEDULE = "no_schedule"
WITH_SCHEDULE = "as_of_schedule"
BASELINE = "pressure_drop_persistence"


def utc(values: pd.Series) -> pd.Series:
    """Reject naïve times rather than silently treating plant local time as UTC."""

    def parse(value: object) -> pd.Timestamp:
        ts = pd.Timestamp(str(value))
        if pd.isna(ts) or ts.tzinfo is None:
            raise ValueError(f"expected a timestamp with UTC offset: {value!r}")
        return ts.tz_convert("UTC")

    return pd.to_datetime(values.map(parse), utc=True)


def chronological_split(
    features: pd.DataFrame, times: pd.DataFrame, test_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use externally recorded availability times; verify campaign and ID ordering."""
    if not 0 < test_frac < 1:
        raise ValueError("test fraction must be strictly between 0 and 1")
    if set(times.columns) != {BATCH_ID, BATCH_TIME}:
        raise ValueError(f"batch times CSV must contain exactly {BATCH_ID!r}, {BATCH_TIME!r}")
    times = times.copy()
    times[BATCH_ID] = pd.to_numeric(times[BATCH_ID], errors="raise")
    times[BATCH_TIME] = utc(times[BATCH_TIME])
    features = features.copy()
    features.index = pd.Index(pd.to_numeric(features.index, errors="raise"), name=BATCH_ID)
    if not features.index.is_unique or not times[BATCH_ID].is_unique:
        raise ValueError("batch IDs must be unique in both features and availability times")
    data = features.join(times.set_index(BATCH_ID), how="left").sort_values(BATCH_TIME)
    if data[BATCH_TIME].isna().any() or not data[BATCH_TIME].is_unique:
        raise ValueError("every feature batch must have a unique availability timestamp")
    if (
        not np.isfinite(data.index.to_numpy(dtype=float)).all()
        or not data.index.is_monotonic_increasing
    ):
        raise ValueError(
            "batch IDs must increase with availability time for the legacy origin guard"
        )
    if data[[CAMPAIGN_ID, CAMPAIGN_BATCH]].isna().any().any():
        raise ValueError("campaign IDs and within-campaign positions are required")
    if not np.isfinite(data[[CAMPAIGN_ID, CAMPAIGN_BATCH]].to_numpy(dtype=float)).all():
        raise ValueError("campaign IDs and within-campaign positions must be finite")
    if (data[CAMPAIGN_BATCH] % 1 != 0).any() or data[CAMPAIGN_BATCH].lt(1).any():
        raise ValueError("campaign positions must be positive integers")
    campaigns = data[CAMPAIGN_ID].drop_duplicates().tolist()
    if data[CAMPAIGN_ID].ne(data[CAMPAIGN_ID].shift()).sum() != len(campaigns):
        raise ValueError("campaigns must not interleave in availability order")
    for _, campaign in data.groupby(CAMPAIGN_ID, sort=False):
        if not campaign[CAMPAIGN_BATCH].diff().dropna().gt(0).all():
            raise ValueError("campaign positions must increase strictly in availability order")
    holdout = max(1, int(np.ceil(len(campaigns) * test_frac)))
    if len(campaigns) - holdout < 2:
        raise ValueError("need at least two training campaigns and one holdout campaign")
    test = data[CAMPAIGN_ID].isin(campaigns[-holdout:])
    return data.loc[~test], data.loc[test]


def training_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Build the one-step design from prior campaigns, never treating gaps as lags."""
    train = train.copy()
    grouped = train.groupby(CAMPAIGN_ID, sort=False)
    contiguous = pd.Series(True, index=train.index)
    for lag, column in enumerate(LAG_TARGET_COLUMNS, start=1):
        train[column] = grouped[TARGET].shift(lag)
        contiguous &= train[CAMPAIGN_BATCH].sub(grouped[CAMPAIGN_BATCH].shift(lag)).eq(lag)
    required = [PRODUCT_ID, TARGET, *LAG_TARGET_COLUMNS, *COVARIATE_COLUMNS]
    return train.loc[contiguous & np.isfinite(train[required]).all(axis=1)]


def campaign_cv(
    train: pd.DataFrame,
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Tune on up to five expanding, whole-campaign folds within the training era."""
    labels = train[CAMPAIGN_ID]
    campaigns = labels.drop_duplicates().tolist()
    if len(campaigns) < 2:
        raise ValueError("need finite fitting rows in at least two training campaigns")
    return [
        (
            np.flatnonzero(labels.isin(campaigns[:i]).to_numpy()),
            np.flatnonzero(labels.eq(campaigns[i]).to_numpy()),
        )
        for i in range(max(1, len(campaigns) - 5), len(campaigns))
    ]


def prepare_schedules(schedule: pd.DataFrame | None) -> dict[float, pd.DataFrame]:
    if schedule is None:
        return {}
    if set(schedule.columns) != set(SCHEDULE_COLUMNS):
        raise ValueError(f"schedule CSV must contain exactly {SCHEDULE_COLUMNS}")
    rows = schedule.copy()
    for col in ("origin_batch_id", "horizon", "product_id"):
        rows[col] = pd.to_numeric(rows[col], errors="raise")
    if not np.isfinite(rows["origin_batch_id"]).all():
        raise ValueError("schedule origin_batch_id must be finite")
    cancelled = rows["horizon"].isna() & rows["product_id"].isna()
    steps = rows.loc[~cancelled, "horizon"]
    products = rows.loc[~cancelled, "product_id"]
    if not np.isfinite(steps).all() or not np.isfinite(products).all():
        raise ValueError("schedule steps require both horizon and product_id")
    if steps.lt(1).any() or (steps % 1 != 0).any():
        raise ValueError("schedule horizons must be positive integers")
    rows["issued_at"] = utc(rows["issued_at"])
    snapshot_key = ["origin_batch_id", "issued_at"]
    if rows.duplicated([*snapshot_key, "horizon"]).any():
        raise ValueError("duplicate step or cancellation in a schedule snapshot")
    snapshot_sizes = rows.groupby(snapshot_key)["horizon"].transform("size")
    if snapshot_sizes.loc[cancelled].gt(1).any():
        raise ValueError("a cancellation cannot share a snapshot with planned steps")
    return {float(origin): snapshot for origin, snapshot in rows.groupby("origin_batch_id")}


def as_of_schedule(
    rows: pd.DataFrame | None, cutoff: pd.Timestamp
) -> tuple[list[float] | None, pd.Timestamp | None, str]:
    """Only the latest available snapshot can authorize the schedule; never stitch revisions."""
    if rows is None:
        return None, None, "missing_snapshot"
    available = rows.loc[rows["issued_at"].le(cutoff)]
    if available.empty:
        return None, None, "missing_as_of_snapshot"
    issued = pd.Timestamp(available["issued_at"].max())
    latest = available.loc[available["issued_at"].eq(issued)].set_index("horizon")
    if latest.index.isna().any():
        return None, issued, "cancelled_snapshot"
    if not set(range(1, HORIZON + 1)).issubset(latest.index):
        return None, issued, "incomplete_snapshot"
    return latest.loc[list(range(1, HORIZON + 1)), "product_id"].tolist(), issued, "ok"


def backtest(
    hx: Hx,
    features: pd.DataFrame,
    times: pd.DataFrame,
    schedule: pd.DataFrame | None,
    *,
    models: list[str],
    test_frac: float,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    train, test = chronological_split(features, times, test_frac)
    fitting = training_rows(train)
    if fitting.empty:
        raise ValueError("no finite, consecutive training rows")
    folds = campaign_cv(fitting)
    fit_models = {
        name: FoulingForecaster(hx, n_jobs=n_jobs).fit(fitting, name, cv_splits=folds)
        for name in models
    }
    supported = set(fitting[PRODUCT_ID])
    modal_product = float(fitting[PRODUCT_ID].mode().iloc[0])
    schedules = prepare_schedules(schedule)
    records: list[dict[str, object]] = []
    audit: list[dict[str, object]] = []
    for campaign_id, campaign in test.groupby(CAMPAIGN_ID, sort=False):
        for i in range(len(campaign)):
            origin = campaign.iloc[i]
            origin_id = float(campaign.index[i])
            cutoff = pd.Timestamp(origin[BATCH_TIME])
            row: dict[str, object] = {
                "campaign_id": campaign_id,
                "origin_batch_id": origin_id,
                "origin_at": cutoff,
                "status": "eligible",
                "schedule_status": "not_evaluated",
                "schedule_issued_at": None,
                "no_schedule_product_source": None,
            }
            audit.append(row)
            # Retrospective scoring eligibility only: no future columns enter inference.
            history = campaign.iloc[: i + 1].tail(2)
            future = campaign.iloc[i + 1 : i + HORIZON + 1]
            position = int(origin[CAMPAIGN_BATCH])
            if (
                len(history) != 2
                or history[CAMPAIGN_BATCH].iloc[0] != position - 1
                or not np.isfinite(history[TARGET]).all()
            ):
                row["status"] = "missing_consecutive_observed_lags"
                continue
            if len(future) != HORIZON or not np.array_equal(
                future[CAMPAIGN_BATCH].to_numpy(), np.arange(position + 1, position + HORIZON + 1)
            ):
                row["status"] = "missing_consecutive_followup"
                continue
            if not np.isfinite(future[TARGET]).all():
                row["status"] = "missing_followup_targets"
                continue

            lags = history[TARGET]
            current_product = origin[PRODUCT_ID]
            known_current = current_product in supported
            assumed = float(current_product) if known_current else modal_product
            row["no_schedule_product_source"] = (
                "last_observed_product" if known_current else "training_mode"
            )
            planned, issued, schedule_status = as_of_schedule(schedules.get(origin_id), cutoff)
            if planned is not None and not set(planned).issubset(supported):
                planned, schedule_status = None, "unseen_planned_product"
            row["schedule_status"], row["schedule_issued_at"] = schedule_status, issued

            scenarios = {NO_SCHEDULE: [assumed] * HORIZON}
            if planned is not None:
                scenarios[WITH_SCHEDULE] = planned
            for scenario, products in scenarios.items():
                paths = {
                    model: fitted.forecast(products, lags, origin_id)[1:]
                    for model, fitted in fit_models.items()
                }
                paths[BASELINE] = np.full(HORIZON, float(lags.iloc[-1]))
                for model, path in paths.items():
                    for h, (target_id, actual, prediction) in enumerate(
                        zip(future.index, future[TARGET], path, strict=True), start=1
                    ):
                        records.append(
                            {
                                "campaign_id": campaign_id,
                                "origin_batch_id": origin_id,
                                "target_batch_id": target_id,
                                "scenario": scenario,
                                "model": model,
                                "horizon": h,
                                "predicted_psi": prediction,
                                "actual_psi": actual,
                                "product_input": None if model == BASELINE else products[h - 1],
                                "schedule_issued_at": issued if scenario == WITH_SCHEDULE else None,
                            }
                        )
    if not records:
        raise ValueError("no holdout origins with two observed lags and five consecutive targets")
    metadata: dict[str, object] = {
        "train_campaigns": train[CAMPAIGN_ID].drop_duplicates().tolist(),
        "test_campaigns": test[CAMPAIGN_ID].drop_duplicates().tolist(),
        "last_train_available_at": train[BATCH_TIME].max().isoformat(),
        "first_test_available_at": test[BATCH_TIME].min().isoformat(),
        "training_rows": len(fitting),
        "campaign_cv_folds": len(folds),
        "horizon": HORIZON,
        "test_fraction_requested": test_frac,
        "model_params": {name: fitted.best_params_ for name, fitted in fit_models.items()},
    }
    return pd.DataFrame(records), pd.DataFrame(audit), metadata


def score(predictions: pd.DataFrame) -> pd.DataFrame:
    """Score all available forecasts and compare the two scenarios on identical origins."""
    matched_ids = predictions.loc[
        predictions["scenario"].eq(WITH_SCHEDULE), "origin_batch_id"
    ].unique()
    groups = {
        "available": predictions,
        "matched_schedule_origins": predictions.loc[
            predictions["origin_batch_id"].isin(matched_ids)
        ],
    }
    records: list[dict[str, object]] = []
    for cohort, frame in groups.items():
        for (scenario, model, horizon), group in frame.groupby(["scenario", "model", "horizon"]):
            pred = group["predicted_psi"].to_numpy()
            actual = group["actual_psi"].to_numpy()
            records.append(
                {
                    "cohort": cohort,
                    "scenario": scenario,
                    "model": model,
                    "horizon": horizon,
                    "n_origins": len(group),
                    "n_campaigns": group["campaign_id"].nunique(),
                    "rmse_psi": rmse(pred, actual),
                    "mae_psi": float(np.mean(np.abs(pred - actual))),
                    "pbias_percent": pbias(pred, actual) if actual.sum() != 0 else np.nan,
                }
            )
    return pd.DataFrame(records)


def synthetic_inputs(hx: Hx, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate an independent plan first, then simulate production against that plan."""
    n_campaigns, n_batches, n_products = 8, 20, 4
    plan = np.random.default_rng(seed + 1).integers(1, n_products + 1, (n_campaigns, n_batches))
    raw = make_synthetic_raw(
        hx,
        seed=seed,
        n_campaigns=n_campaigns,
        n_batches=n_batches,
        n_products=n_products,
        product_plan=plan,
    )
    features = run_pipeline(raw, hx).features
    # In the simulation only, the end of the last recorded interval stands in for
    # the timestamp when the completed batch data became usable.
    times = raw.reset_index().groupby(BATCH_ID, as_index=False)["TS"].max()
    times[BATCH_TIME] = pd.to_datetime(times.pop("TS"), utc=True) + pd.Timedelta(seconds=30)
    start = pd.Timestamp(times[BATCH_TIME].min()) - pd.Timedelta(days=1)
    rows = [
        (c * n_batches + i + 1, start, h, int(plan[c, i + h]))
        for c in range(n_campaigns)
        for i in range(n_batches - HORIZON)
        for h in range(1, HORIZON + 1)
    ]
    return features, times, pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/hx_a.yaml"))
    parser.add_argument("--out", type=Path, default=Path("reports/experiments/chronological"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--batch-times", type=Path)
    parser.add_argument("--schedule", type=Path)
    parser.add_argument("--test-frac", type=float)
    parser.add_argument("--models", default="pls", help="comma-separated subset of pls,svr,gpr")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="synthetic data seed")
    args = parser.parse_args(argv)
    models = list(dict.fromkeys(x.strip() for x in args.models.split(",") if x.strip()))
    if not models or not set(models).issubset(MODEL_REGISTRY):
        parser.error("--models must name at least one of pls,svr,gpr")
    cfg = load_config(args.config)
    if args.synthetic:
        if args.batch_times or args.schedule:
            parser.error("--synthetic constructs its own batch times and advance plan")
        features, times, schedule = synthetic_inputs(cfg.hx, args.seed)
    else:
        if not args.batch_times:
            parser.error("--batch-times is required for plant data; timestamps cannot be inferred")
        features = hxio.load_features(cfg.artefacts.features)
        times = pd.read_csv(args.batch_times)
        schedule = pd.read_csv(args.schedule) if args.schedule else None
    predictions, origins, metadata = backtest(
        cfg.hx,
        features,
        times,
        schedule,
        models=models,
        test_frac=cfg.split.test_frac if args.test_frac is None else args.test_frac,
        n_jobs=args.n_jobs,
    )
    metrics = score(predictions)
    hxio.write_csv(predictions, args.out / "predictions.csv", index=False)
    hxio.write_csv(origins, args.out / "origin_audit.csv", index=False)
    hxio.write_csv(metrics, args.out / "metrics.csv", index=False)
    metadata.update(
        data="synthetic" if args.synthetic else "plant",
        hx=cfg.hx,
        schedule_source=(
            "pre-generated fixture"
            if args.synthetic
            else "external snapshots"
            if args.schedule
            else "none"
        ),
        synthetic_seed=args.seed if args.synthetic else None,
    )
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(metrics.loc[metrics["horizon"].eq(HORIZON)].to_string(index=False))
    if not predictions["scenario"].eq(WITH_SCHEDULE).any():
        print("No eligible as-of schedules; no schedule-conditioned scores were produced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
