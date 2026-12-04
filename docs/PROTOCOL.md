# Forecasting protocol — as implemented

This document describes what `hxfouling` **does**, section by section, with the
module that does it. It is written for a reader who has the paper: wherever the
paper and the code differ in emphasis, the code is the reference. Section 11
lists the two structural properties of the protocol that are easy to misread
from the figures, and section 12 the deviations from the research code.

Throughout, "batch id" is the plant's global batch counter and "campaign" a run
between two cleanings. Everything is per train (`hx="A"` or `"B"`); the two
trains share the code and differ only in the column prefix and the data file.

## 1. Raw export → clean frame (`hxfouling.processing.DataProcessor`)

Input: a 30-second historian export with a `TS` index and fourteen columns —
`batch id` plus thirteen `HX-<x>_` measurements (cooling-water outlet/inlet
temperature and flow, process outlet temperature, inlet/outlet pressure, ΔP,
product id, process inlet temperature, process flow, campaign id, in-use flag,
batch number within the campaign).

1. **Datetime index.** `TS` is parsed to a `DatetimeIndex`. Rows are **not**
   re-sorted; the export is assumed chronological.
2. **Metric conversion** (`hxfouling.units`).
   - Cooling-water flow: US gal/min → t/h as `(x / 264.172) * 60 * 1000 / 1000`
     — m³/min → m³/h → kg/h → t/h. The trailing `* 1000 / 1000` is the
     **water-density assumption** (1 000 kg/m³, i.e. 1 t/m³) written out; it is
     kept in that exact order because it does not cancel bit-for-bit in IEEE-754
     and the clean artefact is reproduced byte-for-byte.
   - Process flow: lb/min → t/h as `(x / 2.205) * 60 / 1000`.
   - Temperatures: °F → °C, `(F − 32) · 5/9`.
   - Derived: `DT CW = CW OUT T − CW IN T`, `DT HX = OUT T − IN T` (the process
     side is being cooled, so `DT HX` is negative).
3. **Dead time.** Keep rows with `in use == 1`, then (sequentially) rows with
   process flow `> 0`, inlet pressure `> 0`, outlet pressure `> 0`. The `in use`
   column is dropped. Nothing is interpolated: dead rows simply disappear.
4. **Batch time.** `Active TSC` = position of the row within its campaign in the
   *surviving* frame × 30 s / 60, in minutes; `batch time` = position within the
   batch × 0.5 min. Both count rows, not wall-clock time, so a dead gap inside a
   campaign is invisible to them.

The clean frame is the original column order minus `in use`, followed by the two
derived columns and the two time columns. `preprocess()` leaves it on
`DataProcessor.clean_frame()`.

## 2. Clean frame → resampled frame (`DataProcessor.aggregate`)

For every batch separately: `resample("10min").mean()`. Bins are aligned to the
clock (epoch multiples of ten minutes), **not** to the batch start, so a batch
that starts mid-bin contributes a partial first bin; resampling per batch means
no bin ever mixes two batches. Rows containing any NaN are dropped. Finally every
campaign with fewer than **5 distinct batches** in the resampled frame is
dropped (parameter `min_batches`). All columns are float afterwards (the ids
included) because the mean promotes them.

## 3. Resampled frame → batch features (`hxfouling.features.batch_features`)

One row per batch, indexed by `batch id` in order of appearance, all float64:

| column | definition |
| --- | --- |
| `Mean dP` | mean of `DP` over the batch's ten-minute rows — **the target** |
| `Total mass` | `trapezoid(FLOW)` with unit spacing — t/h summed over ten-minute steps, **not** multiplied by 1/6 h |
| `Total heat` | `trapezoid(Fw · 4181 · DT CW)` with unit spacing — kJ/h summed over steps (`Cpw = 4181 kJ/(t·K)`) |
| `Average UA` | batch **mean of the per-row ratio** `Q / dTml`, not the ratio of the batch means; `dTml = (dT2 − dT1) / (ln dT2 − ln dT1)` with `dT1 = IN T − CW OUT T`, `dT2 = OUT T − CW IN T`; a row with a non-positive difference yields NaN and is skipped by the mean |
| `Average Tin` | mean of `IN T` |
| `PRODUCT ID`, `CAMPAIGN ID`, `CAMPAIGN BATCH #` | max within the batch (they are constant within a batch) |
| `POSITION` | max of `Active TSC` — minutes of live operation accumulated in the campaign up to this batch |

### Lags (`hxfouling.features.add_lags`, `n_lags=2`)

The whole frame is shifted by one and by two rows **inside each `CAMPAIGN ID`**
and re-joined with `_lag1` / `_lag2` suffixes. Carried forward: `Mean dP`,
`Total mass`, `Total heat`, `Average UA`, `Average Tin`, `POSITION`. Not
carried: `PRODUCT ID` and `CAMPAIGN BATCH #` (dropped) and `CAMPAIGN ID` (the
group key is never returned by a group-by shift). Rows with any NaN are dropped,
so the **first two batches of every campaign leave the modelling frame**. The
lag of the first modelled batch of a campaign is never taken from the previous
campaign.

## 4. Campaign split (`hxfouling.splitting.split_campaigns`)

The test campaigns are drawn with scikit-learn's `resample`:

```python
ids = features["CAMPAIGN ID"].unique()
n_test = round(max(ids) * test_frac)  # test_frac = 0.3
test_ids = resample(ids, replace=False, n_samples=n_test, random_state=seed)  # seed = 42
```

Three properties worth stating: the number drawn is `round(max id × 0.3)` —
based on the **largest campaign id**, not on the number of campaigns; the draw
is without replacement from the ids present; and the split is **random by
campaign, not chronological** — a training campaign may lie after a test
campaign in time. This is the paper's protocol and is preserved; the origin
guard of section 10 does not police it.

## 5. Design matrix (`hxfouling.forecasting.make_predictor`)

For every modelled batch:

```
X = [ one-hot(PRODUCT ID) | Mean dP_lag1 | Mean dP_lag2 | Total mass | Average Tin | Total heat | Average UA ]
y = Mean dP
```

The one-hot encoder is fitted on the **training** products (sorted categories);
a product never seen in training raises at transform time. Note the covariate
order (mass, inlet temperature, heat, UA) — it is the research code's order.

## 6. Models (`hxfouling.models`)

Each learner is a `Pipeline(StandardScaler, model)` inside
`GridSearchCV(cv=TimeSeriesSplit(n_splits=5), scoring="neg_root_mean_squared_error")`;
the best pipeline is refitted on the whole training frame and kept.

| name | estimator | grid |
| --- | --- | --- |
| `pls` | `PLSRegression` | `n_components ∈ range(1, n_features)` |
| `svr` | `SVR(kernel="rbf", cache_size=1000)` | `C ∈ {0.1, 1, 10}`, `epsilon ∈ {0.01, 0.1, 1, 100}`, `gamma ∈ {0.001, 0.01, 0.1, 1}` |
| `gpr` | `GaussianProcessRegressor(Matern(5/2) + Matern(3/2))` | `alpha ∈ {0.01, 0.1, 1}` |

PLS additionally exposes variable-importance-in-projection scores
(`FoulingForecaster.vip_`), a diagnostic only.

## 7. One-step-ahead prediction (`FoulingForecaster.predict`)

For each test row the design matrix uses that row's **own actual** `Mean dP_lag1`
and `Mean dP_lag2`. The prediction is therefore one step ahead given the two true
previous values; it never feeds its own output back. Per test campaign the paper
reports RMSE and PBIAS `= 100 · Σ(pred − actual) / Σ actual`.

The port returns a flat prediction. The research script's PBIAS expression
broadcast a `(n, 1)` PLS prediction against the `(n,)` actuals, which inflates
the **PLS** PBIAS by `n` (the campaign's batch count); SVR and GPR predictions
were already flat. `hxfouling regression` prints both the correct value and the
script-style value so either can be compared with `metrics_prediction_<x>.png`.

## 8. Five-step forecast (`FoulingForecaster.forecast`)

**Origin.** For a test campaign with `n` modelled rows the script sets
`forecast_starts = n − 5`: the origin is the batch five rows before the end,
the two lags are the actual values at the two rows **at and before** the origin,
and the forecast covers the five rows after it.

**Single-origin recursive path.** One model, fitted once on the training
campaigns, is rolled forward from that single origin:

```
ŷ_prev2, ŷ_prev1 = lag2, lag1                 # actual values at origin−1 and origin
for k in 1..5:
    X_k = [ onehot(product_k) | ŷ_prev1 | ŷ_prev2 | covariate averages of product_k ]
    ŷ_k  = model(X_k)
    ŷ_prev2, ŷ_prev1 = ŷ_prev1, ŷ_k
return [actual(origin), ŷ_1, …, ŷ_5]
```

There is **no refit per step and no rolling origin**: the model is never
re-estimated, and the origin never moves. The first element of the returned path
is the actual value at the origin so that a plot aligns six points.

**Future covariates.** The four covariates of every future step are the
**per-product training averages** — `groupby("PRODUCT ID").mean()` of `Total
mass`, `Average Tin`, `Total heat`, `Average UA` over the lagged **training**
frame. The future *product ids* come from the schedule, which is known in
advance by assumption; no actual future covariate or actual future ΔP enters
the path.

## 9. Monte-Carlo cone (`FoulingForecaster.monte_carlo_forecast`)

The recursion of section 8 is repeated `runs` times (1 000 in the paper's
script, 10 000 in the research module's default); in every run and at every
step:

1. the covariate vector is **one training row of that product, resampled with
   replacement** (not the average);
2. a **training residual** — `y_train − model(X_train)`, resampled with
   replacement — is **added** to the step's prediction;
3. the noisy prediction becomes the next step's `lag1`, so noise compounds
   through the recursion.

Pointwise across runs: the median is the cone's centre and the `(100 − c, c)`
percentiles (linear interpolation) its band, `c = 95 %` in the paper. The origin
element is common to all runs, so the band has zero width there. The port draws
from a seeded `numpy.random.Generator`; the research code drew from the global
NumPy RNG without a seed, so the random stream differs while the scheme is the
same.

Forecast metrics per test campaign are RMSE and PBIAS of the path (and of the
cone's median) over the five steps against the actuals.

## 10. Origin guard (`hxfouling.guard`)

A forecast must only be fed values that were known at the origin.

- `check_origin(features, origin_batch_id)` raises `FutureDataError` when any row
  with `batch id > origin` is present in the frame that supplied the inputs. The
  product schedule is not an input to this check — it is known in advance.
- `FoulingForecaster.forecast(products, lags, origin_batch_id)` requires `lags`
  to carry batch ids (a `Series` indexed by `batch id`, oldest first, or a
  mapping): every id must be `≤ origin` (`FutureDataError`) and the newest must
  **be** the origin (`ValueError`). A plain two-value sequence is accepted only
  when the guard is disabled.
- `origin_inputs(campaign, origin, horizon)` builds guard-safe inputs: the lags
  from the rows at or before the origin, the schedule from the rows after it.
- `HXF_DISABLE_GUARD=1` turns the checks off. It exists only so the test suite
  can prove the guard is live (`tests/test_guard.py` fails when it is set).

What the guard deliberately does **not** check: whether a *training* campaign
lies chronologically after the origin (the random split of section 4 allows it),
and future covariates (none are used by design).

## 11. Two properties that are easy to misread from the figures

1. **The five-step forecast is a single-origin recursive path.** The origin sits
   five rows before the end of the test campaign and the same fitted model is
   rolled forward five times with its own predictions fed back as lags. It is not
   a refit-per-step procedure, not a rolling origin, and not a direct multi-step
   model.
2. **`TimeSeriesSplit` folds cut across concatenated campaigns.** The grid
   search's cross-validation splits the training frame *positionally*: rows are
   ordered by batch id across all training campaigns, fold `k` trains on roughly
   the first `k/6` of them and validates on the next sixth. A fold boundary can
   therefore fall inside a campaign, a validation block can contain the tail of
   one campaign and the head of another, and — because campaigns are assigned to
   training at random — a validation block can be chronologically earlier than
   its training block. It is not a campaign-wise or a chronological
   cross-validation. Both properties are preserved unchanged (ruling R8).

## 12. Deviations from the research code (mechanical API updates only)

- `OneHotEncoder(sparse_output=False)`, `root_mean_squared_error`,
  `np.trapezoid`, `.loc`-style assignment instead of chained assignment, no
  global `warnings.filterwarnings("ignore")`, `reg.fit` called once, the
  variable-importance loop stores a scalar under NumPy ≥ 2, `predict` returns a
  flat array (section 7).
- Column names are built from the train label; the `B` twin of the module is the
  same code with `hx="B"`.
- **The `B` twin's `_average_train` is not reproduced.** In the research file
  for train B every product was mapped to the *first* product's training
  averages, so a B forecast used the same covariates for every product. The
  port uses each product's own averages for both trains. This is the one
  behavioural difference between the port and the B file, and it is a correction
  of a copy-paste defect, not a modelling choice; it is flagged for review in
  the Phase 1 report.
- Campaigns with fewer than `horizon + 2` modelled rows cannot supply two lags
  before the origin; the regression skips them for the forecast metrics and says
  so, where the research script would have indexed an empty slice.

## 13. Mechanistic core (`hxfouling.mechanistic.hx_pressure`, Phase 2)

A shell-and-tube exchanger with `N = 900` tubes of design diameter
`D0 = 0.01905 m` and length `L = 6 m`; the process stream flows at `M` t/h in
total (`M/N` per tube); viscosity `μ = 1e-3 Pa·s`; one row advances `dt = 1/6 h`.
A fouling layer deposits at a rate proportional to throughput with coefficient
`yf`, shrinking the diameter by `yf · (M/N) · dt / (π ρ L D0)` per step;
velocity `u = (M/N) / (ρ A)`, Reynolds `Re = ρ u D / μ`, Blasius friction
`f = 4 · 0.079 · Re^(−0.25)`, `ΔP = f · (L/D) · ρ · u²/2`, returned in psi
(`/ 6894.757`) together with the diameter path. `k = (yf, ρ)` is fitted by the
hybrid scripts; the loop is kept sequential because a cumulative-sum rewrite
would round differently.
