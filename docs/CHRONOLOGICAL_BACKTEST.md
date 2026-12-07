# Chronological five-batch backtest

This is a new experiment, not a change to the published random-split reproduction.
It reuses the one-step model, recursive lag updates and per-product historical
covariate averages from `FoulingForecaster`. No holdout campaign is used to
select model parameters, fit the encoder, model or scaler, or estimate product
covariate averages.

## Forecast contract

- For each held-out campaign, issue a forecast at each completed batch with two
  consecutive observed pressure drops. The backtest scores only origins with
  five consecutive subsequently measured batches in the same campaign. Report
  that retrospective selection explicitly: the experiment does not show that
  five more batches, or the cleaning time, were known when a forecast was made.
- Freeze inference at the origin. After the first step, use predicted pressure
  drop wherever a lag has not yet been observed. Future measured mass, inlet
  temperature, heat, UA, pressure drop and actual product are not predictors.
  The four covariates use product means calculated from training rows only.
- **No schedule:** repeat the last observed product for all five steps; use the
  most frequent product in training if that product is absent or unsupported.
  This is a simple origin-available product assumption, not a claim that the
  actual product remains unchanged. Also score the naïve constant-pressure-drop
  baseline, which needs no product assumptions.
- **As-of schedule:** use the latest single archived snapshot available by that
  origin. Require five planned products supported by training. Do not repair a
  partial snapshot with older revisions or use a schedule reconstructed from
  the realized historian sequence. If none qualifies, report why and score only
  the no-schedule case. Plan changes are part of the forecasting problem: score
  forecasts against actual pressure drop for the next physical batches, not
  selected only when the production plan was followed.

Chronology is sorted by batch availability, not campaign labels. The latest
`ceil(test_frac x campaign_count)` whole campaigns are held out; all earlier
campaigns form one frozen training set. Within that set, expanding whole-campaign
folds tune the one-step learner using the existing search and scaling; the product
category vocabulary is shared across those tuning folds from the training set.
The chosen model is refitted on all training campaigns before any testing.
This is a temporal holdout with rolling forecast origins, not rolling model
retraining. Compare multiple models on the holdout only if labelled exploratory;
choose the primary model and split before seeing those results.

## Run on synthetic data

From the repository root:

```sh
uv sync --locked
uv run python experiments/forecast_chronological.py --synthetic --models pls
```

The synthetic case generates a plan **before** simulating production, then runs
against that plan. It demonstrates the two paths but is not validation of plant
performance or of the availability or reliability of plant production schedules.
It is intentionally a perfect-compliance fixture.

## Run on private plant data

Use a config that points at the private per-batch feature CSV. Keep inputs and
outputs out of Git; choose a protected output directory. Either supply the
following sidecars as CSVs or omit the schedule sidecar to run the no-schedule
case only. Use ISO 8601 timestamps with explicit UTC offsets (for example
`2026-01-05T14:00:00+01:00`).

1. **Batch availability** (`--batch-times`, required): columns `batch id`,
   `available_at`. Each feature row needs a unique ID and timestamp. Use when
   the completed batch's pressure drop, product and covariates were actually
   available to the system (include reporting latency, if any). IDs must strictly
   increase with time to agree with the existing lag guard. Campaigns must not
   interleave, and within-campaign positions may have gaps but must not reset.
   Verify the per-batch feature export was computed without post-batch
   information, e.g. no smoothing across future batches.
2. **Archived schedule** (`--schedule`, optional): columns
   `origin_batch_id,issued_at,horizon,product_id`. Each row is a planned product
   for a relative step (`1` through `5`) of one snapshot. `issued_at` is when
   that version became visible to the forecasting system, not a later export
   timestamp. If the planning system stores absolute jobs, convert to relative
   steps using only the archived plan and the progress known at that origin;
   don't align using later execution. An incomplete revision leaves the schedule
   unscored. For a full cancellation, write one row with the origin and the
   cancellation's `issued_at`, leaving both `horizon` and `product_id` blank.
   For example: `120,2026-01-05T14:00:00+01:00,,`. Do not include planned steps
   at the same origin and timestamp as a cancellation. A cancellation is logged
   as `cancelled_snapshot`; the previous plan is not reused, and a later-issued
   complete plan can reinstate schedule scoring once it is available.
   Compare the schedule's own timezone and actual publication latency with the
   batch timestamps before using the conditioned result.

```sh
uv run python experiments/forecast_chronological.py \
  --config configs/hx_a.yaml --batch-times data/raw/batch_availability.csv \
  --schedule data/raw/schedule_as_issued.csv --models pls \
  --out /your/private/output/hx-backtest
```

## Read the results

- `metrics.csv`: RMSE and MAE (psi), P-Bias (%; positive means overprediction),
  and counts of origins and campaigns by horizon, scenario and model. Report
  horizon 5 explicitly. **Compare schedule vs no schedule using
  `matched_schedule_origins`**, not the two `available` rows, whose origins can
  differ. Use `available` to report no-schedule performance over all scorable origins.
- `predictions.csv`: individual origin, target, model and horizon predictions
  and observed values for audit. `origin_audit.csv`: skipped origins, snapshot
  availability and the no-schedule product fallback. Report the proportion of
  eligible origins with a usable schedule alongside the matched comparison.
- `run.json`: campaign lists, timestamp boundary, model parameters and data type.

This patch reports point accuracy only. It does not validate uncertainty
intervals or demonstrate a maintenance alert. For manuscript-level uncertainty
on error estimates, resample at campaign level rather than treating overlapping
origin windows as independent. If you have no genuine schedule archives, use
the no-schedule results as the deployment-facing evaluation and omit any claim
that production-plan-conditioned performance was verified on the plant.
