# Hybrid strategies — a mechanistic core combined with data-driven learners

`hxfouling.hybrid` ports the five research scripts `hybrid_model_*.py`. Each is a
class with `fit(train)` / `predict(test)` over a
`hxfouling.pipeline.FeatureFrames` (the resampled frame and the lagged batch
features of the same campaigns). The strategies share one split and one
mechanistic parameter fit; what differs is **what each variant feeds its
data-driven model** — documented below variant by variant, never merged.

## 1. Shared core (`hxfouling.hybrid.parameters`, `hxfouling.hybrid.evaluate`)

| piece | as in the scripts | where |
| --- | --- | --- |
| inputs | the `clean_resample` and `features` files of one train; the features get the two within-campaign lags (`lag_maker`) | `FeatureFrames.resampled`, `.lagged` |
| split | `round(max(campaign id) × 0.2)` test campaigns drawn without replacement from the **resampled** frame's campaigns, applied to both frames | `split_hybrid` → `splitting.draw_test_campaigns` |
| repeats | 30 random splits; the scripts' loop was unseeded, every repeat `k` here draws with `seed + k` | `repeated_cv` |
| core | `hx_pressure(flow, (yf, rho))` — Blasius friction, diameter shrinking with throughput | `hxfouling.mechanistic` |
| parameter fit | per campaign `least_squares(fun_opt, (1e-6, 1000), method="lm")` on `(FLOW, DP)`, then the mean pair over the training campaigns | `fit_campaign_parameters`, `fit_hx_parameters` |
| mechanistic KPI | mean of the simulated dP over each batch's resampled rows | `mech_batch_means` |
| KPI reference models | the Phase 1 forecasters `pls` / `svr` / `gpr` on the lagged training features (the forecasting grids) | `FoulingForecaster` |
| error models | PLS (`n_components ∈ range(1, n)`) and an MLP (one hidden layer of width `ceil((n+1)/2) … n`, `logistic` / `tanh` / `relu`, Adam, batch size 32 and 500 iterations, **seeded**) | `hxfouling.hybrid.models` |
| cross-validation | `GridSearchCV(TimeSeriesSplit(5), neg RMSE)` for every learner, as everywhere in the package | `hxfouling.models` |
| score | RMSE against the actual KPI over every modelled test batch, one row per repeat and output | `HybridPredictions.rmse_by_output` |

Campaigns are visited in order of appearance in the resampled frame; every
output is aligned row by row with `test.lagged` (a misalignment raises instead
of silently producing NaNs as `np.mean` over an empty batch would).

## 2. The five variants

| variant | research script | target the data-driven model learns | inputs of the data-driven model | hybrid prediction | outputs |
| --- | --- | --- | --- | --- | --- |
| `competitive` | `hybrid_model_competitive.py` | the KPI (stacking level) | **stack 1:** (mechanistic batch mean, PLS prediction); **stack 2:** (mechanistic, PLS, SVR, GPR) | `w · mech + (1 − w) · PLS` with `w` fitted by bounded least squares; a one-component PLS on stack 1; a PLS on stack 2 | Mechanistic, PLS, SVR, GPR, Hybrid Weighted, Hybrid PLS, Hybrid PLS2 |
| `cooperative_high` | `hybrid_model_cooperative_high_level.py` | **batch error** `KPI − mechanistic batch mean` | one-hot(product), `Total mass` | mechanistic batch mean **+ predicted error** (PLS and MLP) | Mechanistic, Mechanistic+PLS, Mechanistic+MLP, PLS, SVR, GPR |
| `cooperative_high2` | `hybrid_model_cooperative_high_level2.py` | batch error (as above) | the **full design matrix**: one-hot(product), `dP_lag1`, `dP_lag2`, `Total mass`, `Average Tin`, `Total heat`, `Average UA` | as above | as above |
| `cooperative_low` | `hybrid_model_cooperative_low_level.py` | **sample error** `DP − simulated dP` of every resampled row | one-hot(product), process `FLOW` of the row | the correction is added **per row**, then averaged over the batch | as above |
| `serial` | `hybrid_model_serial.py` | the **KPI itself** (not a residual) | the full design matrix **plus** two mechanistic regressors: the core's batch mean (`Mean dP Mech`) and the diameter lost over the batch (`Diameter` = first − last simulated tube diameter) | PLS, SVR (the serial script's own, coarser grid: `C ∈ {0.1, 1, 10}`, `gamma ∈ {0.01, 0.1, 1}`, `epsilon ∈ {0.1, 1, 100}`) and GPR on the augmented matrix | Mechanistic, PLS, SVR, GPR, Hybrid PLS, Hybrid SVR, Hybrid GPR |

"High" and "low" are the level at which the core's error is measured and
corrected — per batch (KPI level) or per resampled row (sample level); the
"2" widens the error model's inputs from the product and the batch mass to
the whole design matrix.

## 3. Notes on the research scripts (literal reading kept)

1. **`cooperative_low` cannot run as written.** The script defines `df_train`,
   `df_test` and `dff_test` but never `dff_train`, then fits the three KPI
   forecasters on `dff_train`. In the interactive session it was written in the
   name would have leaked from a previously run script — with whatever split
   that script had drawn. The port uses the training split of the lagged
   features, the line the other four scripts share. This is the one place
   where the port had to supply a missing definition; it is flagged in the
   Phase 2 report.
2. **`serial` fits the KPI, not a residual.** The script's target is
   `dff_train["Mean dP"]`; the mechanistic quantities are extra regressors. A
   residual formulation ("PLS/SVR/GPR on the residual") would be a different
   model and is **not** implemented.
3. In the two `cooperative_high` scripts the line averaging the per-campaign
   parameters sits inside the campaign loop; after the last iteration it equals
   the mean over all campaigns, which is what the port computes.
4. `competitive` drops the first two batches of every campaign's mechanistic
   stack (`dP_mean[2:]`) so that it lines up with the lagged frame; the
   cooperative variants instead compute the batch means over the lagged frame's
   own batch ids.
5. The scripts' `Parallel(n_jobs=multiprocessing.cpu_count())` over an unseeded
   `range(30)` is `repeated_cv(..., repeats=30)` with `n_jobs=...` and every
   repeat seeded (the MLPRegressor is seeded too).
6. The scripts' RMSE tables and box plots are reproduced by
   `experiments/hybrid.py --variant <name>` (`metrics.csv`, `summary.md`,
   `figures/rmse_hybrid_<name>.png`).

## 4. Running

```bash
uv run python experiments/hybrid.py --variant serial --synthetic   # stand-in, 5 repeats
uv run python experiments/hybrid.py --variant competitive          # real data, 30 repeats
uv run python experiments/hybrid.py --variant cooperative_high2 --n-jobs 4 --repeats 30
```

```python
from hxfouling.hybrid import HYBRID_VARIANTS, build_hybrid, repeated_cv, split_hybrid
from hxfouling.pipeline import synthetic_feature_frames

frames = synthetic_feature_frames("A")  # dP planted from the mechanistic core
train, test, ids = split_hybrid(frames, 0.2, 0)  # 20 % of the campaigns, seeded
preds = build_hybrid("serial", "A").fit(train).predict(test)
preds.rmse_by_output()  # {'Mechanistic': ..., 'Hybrid PLS': ..., ...}
scores = repeated_cv("serial", frames, n_jobs=4, repeats=30)  # one row per random split
```

The synthetic stand-in `hxfouling.synthetic.make_synthetic_resampled` generates
the resampled frame directly (the hybrid scripts never touch the raw export)
with `DP = hx_pressure(flow, (yf, rho)) + product offset + noise`, so the core
has a signal to fit: `fit_hx_parameters` recovers the planted `yf` to within
about ten percent and `rho` to within one percent on it (the product offsets
blur `yf` slightly).

On the plant data the campaign-mean core alone is far off the KPI (an RMSE of
several psi against well under one psi for the data-driven models), so none of
the hybrids improves on the plain models there — the finding the research
scripts were written to establish; the numbers are in the private experiment
reports, not in this repository.
