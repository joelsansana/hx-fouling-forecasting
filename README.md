# hxfouling — forecasting fouling in a heat exchanger

`hxfouling` forecasts the **fouling level of a heat exchanger five batches
ahead**, with an uncertainty cone, from the plant's own historian data — and
ships the mechanistic and hybrid models that were built around that forecast.

## What it is about

When a heat exchanger fouls, its tubes narrow and the pressure drop across the
exchanger creeps up batch after batch. Eventually the plant has to stop and
clean it. Knowing **how fast the pressure drop will rise over the next few
batches** lets a plant plan that cleaning instead of reacting to it.

The quantity forecast is the plant's fouling KPI: the **mean pressure drop
over one batch** (psi). A *campaign* is the run between two cleanings; the KPI
rises within a campaign and resets when the exchanger is cleaned (left panel
below). The forecaster learns the KPI from the previous two batches and the
batch's product and operating conditions, and is asked for the KPI of the
next five batches given the product schedule.

![Synthetic overview: the KPI rises within a campaign and resets at every cleaning; a five-step forecast with its Monte-Carlo cone](docs/figures/synthetic_overview.png)

*Generated from synthetic data (`make docs-figure`); the plant data are not
distributed (see [Data](#data)).*

## How the forecast works

It is a **two-stage idea**: a model that is good one step ahead is rolled
forward recursively.

1. **One-step model.** Partial least squares, support-vector regression or a
   Gaussian process — fitted on the training campaigns — predicts a batch's KPI
   from its product (one-hot), the KPI of the two previous batches, and four
   operating covariates.
2. **Recursive roll-forward.** From an *origin* (five modelled batches before
   the end of a campaign) the model is rolled forward five times, each time
   feeding its own prediction back as the lag and taking the future
   covariates from the product's training averages.
3. **Monte-Carlo cone.** Step 2 is repeated a thousand times, each step
   resampling a training covariate row of the product and adding a resampled
   training residual; the pointwise median and percentiles form the cone
   (right panel above).
4. **Origin guard.** A forecast is only fed values that were known at the
   origin: the lags carry batch ids and are validated against the origin
   (`FutureDataError` otherwise). `HXF_DISABLE_GUARD=1` exists only so the
   test suite can prove the guard is live.

The protocol is documented exactly as implemented in
[`docs/PROTOCOL.md`](docs/PROTOCOL.md); wherever the paper and the code differ
in emphasis, the code is the reference. The research code's two bugs and the
data-bundle findings are recorded in [`docs/known-issues.md`](docs/known-issues.md).

### Hybrid models

Besides the three data-driven models, `hxfouling.hybrid` ports the five
research strategies that combine a **mechanistic pressure-drop core** (Blasius
friction in tubes whose diameter shrinks with throughput) with data-driven
learners — competitive stacking, cooperative correction of the core's error at
batch or sample level, and a serial grey-box model. Each is a class with
`fit` / `predict`; [`docs/hybrid.md`](docs/hybrid.md) says exactly what each
variant feeds its learner.

## Install

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone <this repository>
cd hx-fouling-forecasting
uv sync                      # core: numpy, pandas, scipy, scikit-learn, matplotlib, typer, pydantic
uv sync --extra diagnostics  # optional: umap for hxfouling.diagnostics
```

Or install the package on its own: `pip install .` (or `pip install ".[diagnostics]"`).

## Quickstart on synthetic data

No plant data are needed to run everything:

```bash
uv run hxfouling demo --hx A          # preprocess -> features -> split -> PLS -> 5-step forecast + cone
```

```python
from hxfouling.forecasting import FoulingForecaster, origin_inputs
from hxfouling.pipeline import synthetic_pipeline
from hxfouling.splitting import split_campaigns

frames = synthetic_pipeline("A")  # raw -> clean -> resampled -> features -> lags
train, test, test_ids = split_campaigns(frames.lagged)  # 30 % of the campaigns held out, seed 42
fc = FoulingForecaster("A").fit(train, "pls")  # grid-searched PLS pipeline
campaign = test[test["CAMPAIGN ID"] == test_ids[0]].sort_index()
origin = float(campaign.index[-6])  # five modelled batches before the end
products, lags = origin_inputs(campaign, origin, 5)  # guard-safe inputs
path = fc.forecast(products, lags, origin)  # [actual(origin), y1, ..., y5]
cone = fc.monte_carlo_forecast(products, lags, origin, runs=1000, random_state=0)
```

With the proprietary exports in `data/raw/` the CLI runs the real pipeline:
`uv run hxfouling preprocess --hx A`, `features`, `train`, `forecast`,
`regression` (reproduces the original artefacts and metrics; `--help` for
every command).

## Experiments as code

The research scripts are reproducible runners over the package (synthetic with
`--synthetic`, real data through `configs/`):

| runner | research script | writes |
| --- | --- | --- |
| `experiments/forecast_a.py` | `script_fouling_forecasting.py` | `reports/experiments/forecast_a/{metrics.csv, figures/*.png, summary.md}` |
| `experiments/transfer_a_to_b.py` | `script_fouling_forecasting_A_to_B.py` | `reports/experiments/transfer_a_to_b/…` |
| `experiments/hybrid.py --variant <name>` | the five `hybrid_model_*.py` | `reports/experiments/hybrid_<name>/…` |

```bash
make experiment-a                 # = uv run python experiments/forecast_a.py
make experiment-ab                # = uv run python experiments/transfer_a_to_b.py (private config)
make hybrid VARIANT=serial        # = uv run python experiments/hybrid.py --variant serial
uv run python experiments/forecast_a.py --synthetic          # no data needed
uv run python experiments/forecast_a.py --legacy-pbias        # the paper's (inflated) PLS P-Bias, labelled
```

Metrics are the correct RMSE and P-Bias by default; `metrics.csv` also carries
the research script's P-Bias (`pbias_pred_script`, `n` times too large for
PLS) for comparison with the paper. The A→B runner's campaign exclusion list
is private: copy `configs/transfer_a_to_b.example.yaml` to
`configs/private/transfer_a_to_b.yaml` (git-ignored) and fill it in.

Three notebooks under `notebooks/` walk through the same material on synthetic
data (`make notebooks` executes them; outputs are stripped on commit):

- `01_forecasting_walkthrough.ipynb` — the whole chain, forecast and cones;
- `02_transfer_a_to_b.ipynb` — fitting on one train and scoring on another;
- `03_hybrid_variants.ipynb` — the five hybrid strategies on one split and over
  repeated splits.

## Data

**The plant data are proprietary and are not distributed.** They are covered by
a non-disclosure agreement with the data owner and must never be committed:
`data/raw/` is git-ignored, the pre-commit guards refuse proprietary file
types outside `data/synthetic/` and confidential marker strings, and the
public repository carries no product or campaign identifiers. A collaborator
who holds a copy of the exports finds their provenance (rows, period, digests)
in [`data/README.md`](data/README.md); the fields are described in
[`docs/data_dictionary.md`](docs/data_dictionary.md).

Everything public runs on **synthetic data**: `hxfouling.synthetic` generates
raw-schema exports with a planted fouling trend that resets at every cleaning
(`data/synthetic/*.csv` are produced by it), and a resampled-schema stand-in
whose pressure drop follows the mechanistic core for the hybrid models.

## Chronological backtest

For a separate deployment-style evaluation, use
[the chronological five-batch backtest](docs/CHRONOLOGICAL_BACKTEST.md). It
holds out the latest campaigns and scores forecasts with and without archived
as-of production schedules, alongside a pressure-drop persistence baseline.
The original research experiment and its random campaign split are unchanged.

## Reproducibility and tests

```bash
make check        # ruff + ruff format + mypy (strict) + pytest (coverage gate) + id guard
make test         # the suite with the whole-suite coverage gate (>= 80 %)
make test-fast    # without coverage
```

The suite covers the port against the research protocol (the one-step recursion
by hand, the seeded Monte-Carlo cone, the split), the guard (it fails when
`HXF_DISABLE_GUARD=1` is set — that is the proof it is live), the experiment
and hybrid code paths, the cone and the diagnostics. The golden regression
against the original artefacts needs the private exports:

`uv run hxfouling regression --hx A` / `--hx B`.

## Documentation

- [`docs/PROTOCOL.md`](docs/PROTOCOL.md) — the forecasting protocol exactly as implemented
- [`docs/hybrid.md`](docs/hybrid.md) — the five hybrid strategies, variant by variant
- [`docs/data_dictionary.md`](docs/data_dictionary.md) — every frame and field, public-safe
- [`docs/known-issues.md`](docs/known-issues.md) — the research code's two bugs, the data bundle, what is kept as is
- [`data/README.md`](data/README.md) — data provenance and the synthetic stand-ins
- [`CHANGELOG.md`](CHANGELOG.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CITATION.cff`](CITATION.cff)

## License

MIT — see [LICENSE](LICENSE). The data are not covered by this license.
