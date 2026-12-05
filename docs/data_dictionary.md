# Data dictionary

Every frame the package produces, field by field, with units. It describes
**structure only**: no plant, product or campaign identifiers appear here, and
the data themselves are proprietary (see `data/README.md`). Column names are
built from the train label (`"A"` or `"B"`) by `hxfouling.schema.col`; `<x>`
stands for that label. The synthetic stand-ins follow the same layout exactly.

## 1. Raw export — `data/raw/Dataset2_HX-<x>_*.csv` (proprietary)

One row per timestamp, 30-second cadence, as exported by the plant historian.

| column | unit as exported | meaning |
| --- | --- | --- |
| `TS` (index) | date-time, UTC-naive | sample timestamp |
| `batch id` | integer | the plant's global batch counter (dead time carries the id of the batch it precedes) |
| `HX-<x>_CW OUT T` | °F | cooling-water outlet temperature |
| `HX-<x>_CW IN T` | °F | cooling-water inlet temperature |
| `HX-<x>_CW FLOW` | US gal/min | cooling-water flow |
| `HX-<x>_OUT T` | °F | process outlet temperature |
| `HX-<x>_IN P` | psi | process inlet pressure |
| `HX-<x>_OUT P` | psi | process outlet pressure |
| `HX-<x>_DP` | psi | pressure drop over the exchanger |
| `HX-<x>_PRODUCT ID` | id (NDA) | product being processed |
| `HX-<x>_IN T` | °F | process inlet temperature |
| `HX-<x>_FLOW` | lb/min | process flow |
| `HX-<x>_campaign id` | id (NDA) | run between two cleanings |
| `HX-<x>_in use` | 0 / 1 | equipment in use flag (dead time = 0) |
| `HX-<x>_campaign batch #` | integer | batch number within the campaign |

## 2. Clean frame — `DataProcessor.clean_frame()`

Metric units, dead time removed, `in use` dropped, three columns added.

| column | unit | meaning |
| --- | --- | --- |
| `HX-<x>_CW FLOW` | t/h | `(gal/min / 264.172) × 60 × 1000 / 1000` (water density written out) |
| `HX-<x>_FLOW` | t/h | `(lb/min / 2.205) × 60 / 1000` |
| temperatures | °C | `(°F − 32) × 5/9` |
| `HX-<x>_DT CW` | °C | `CW OUT T − CW IN T` |
| `HX-<x>_DT HX` | °C | `OUT T − IN T` (negative: the process stream is cooled) |
| `Active TSC` | min | position of the row within its campaign in the surviving frame × 0.5 |
| `batch time` | min | position of the row within its batch × 0.5 |

## 3. Resampled frame — `*_clean_resample.csv`

Per batch, the ten-minute mean of every clean column (bins aligned to the
clock). Same columns as the clean frame; ids are float after the mean.
Campaigns with fewer than five batches are dropped.

## 4. Batch features — `*_features.csv`, index `batch id`

One row per batch (`hxfouling.features.batch_features`), all float64.

| column | unit | meaning |
| --- | --- | --- |
| `Mean dP` | psi | mean `DP` over the batch's ten-minute rows — **the forecasting target (KPI)** |
| `Total mass` | t/h · steps | `trapezoid(FLOW)` with unit spacing (not multiplied by 1/6 h) |
| `Total heat` | kJ/h · steps | `trapezoid(CW FLOW × 4181 × DT CW)` with unit spacing |
| `Average UA` | kJ/(h·°C) per row, mean | batch mean of the per-row ratio heat / log-mean temperature difference |
| `Average Tin` | °C | mean process inlet temperature |
| `PRODUCT ID` | id (NDA) | product of the batch (max within the batch) |
| `CAMPAIGN ID` | id (NDA) | campaign of the batch (max within the batch) |
| `CAMPAIGN BATCH #` | integer | batch number within the campaign |
| `POSITION` | min | `Active TSC` at the end of the batch |

### Lags (`hxfouling.features.add_lags`, two lags)

`Mean dP_lag1`, `Mean dP_lag2`, `Total mass_lag{1,2}`, `Total heat_lag{1,2}`,
`Average UA_lag{1,2}`, `Average Tin_lag{1,2}`, `POSITION_lag{1,2}`: the value
one / two batches earlier **within the same campaign**. The first two batches of
every campaign leave the frame.

### Design matrix of the forecasting models

`[ one-hot(PRODUCT ID) | Mean dP_lag1 | Mean dP_lag2 | Total mass | Average Tin | Total heat | Average UA ]`

## 5. Experiment outputs — `reports/experiments/<name>/metrics.csv` (private on real data)

One row per model and test campaign (`hxfouling.evaluation.METRIC_COLUMNS`).

| column | meaning |
| --- | --- |
| `model` | `pls`, `svr` or `gpr` |
| `campaign` | test campaign id (NDA on real data) |
| `n_batches` | modelled batches of the campaign |
| `origin_batch` | batch id the five-step forecast starts from |
| `rmse_pred`, `pbias_pred` | one-step prediction: RMSE (psi) and percent bias (correct) |
| `pbias_pred_script` | the research script's P-Bias (`n` times too large for PLS; `docs/known-issues.md`) |
| `rmse_fc`, `pbias_fc` | recursive five-step path vs the actuals |
| `rmse_mc`, `pbias_mc` | Monte-Carlo median path vs the actuals |
| `cone_width_mean` | mean `upper − lower` of the cone (psi) |

Hybrid runs (`reports/experiments/hybrid_<variant>/metrics.csv`): one row per
random split, one column per output — RMSE in psi against the actual KPI over
all modelled test batches (`docs/hybrid.md`).

## 6. Synthetic stand-ins (`data/synthetic/`, tracked)

`hx_a_raw.csv` / `hx_b_raw.csv` follow section 1 exactly with product ids
`1…n`, campaign ids `1…m` and a planted KPI `DP = 3.6 + 0.12 × (batch − 1) +
product offset + noise` psi (see the generator docstring). The resampled
stand-in used by the hybrid strategies follows section 3 with
`DP = mechanistic core(flow) + product offset + noise`.
