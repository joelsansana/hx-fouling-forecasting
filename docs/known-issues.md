# Known issues

Properties of the research code that the port preserves, corrects or could not
follow literally, and what this repository does about each. Product and
campaign ids are deliberately absent from this file; the private Phase 1 and
Phase 2 reports carry the numbers.

## 1. Two bugs in the research code

### 1.1 The P-Bias of the research scripts is `n` times too large for PLS

The forecasting scripts computed the percent bias of a test campaign as

```python
pbias = 100 * (np.sum(y_pred - y_test.values) / np.sum(y_test.values))
```

on the prediction **as the model returned it**. PLS returned an `(n, 1)` array,
so `y_pred - y_test` broadcast to `(n, n)` — every prediction was paired with
every actual — and the sum came out `n` times too large (SVR and GPR returned
flat arrays and were unaffected). The PLS box plot in the paper
(`metrics_prediction_<train>.png`, whiskers of tens of percent) carries that
value; the correct PLS P-Bias is of the order of a few percent.

**What the port does.** Every metric uses the correct P-Bias
(`hxfouling.metrics.pbias`). The script's value is available for reference as
`pbias_script` (regression reports, `metrics.csv`) and behind
`--legacy-pbias` (experiment runners), where it is labelled as the legacy
script broadcast. It is never the default. (The Phase 1 regression report
applied the broadcast to every model's `pbias_script` column; since Phase 2 the
column is the script's shape-dependent expression — inflated for PLS only,
equal to the correct value for SVR and GPR — which is also how the Phase 1
original-code replay recorded it.)

### 1.2 The B twin of the forecasting module mapped every product to one product's covariates

In the research module for train B, `_average_train` stored the per-product
training covariate averages under the same key for every product, so a B
forecast used the first product's averages for all products. The paper's HX-B
figures were produced by the A→B script, which imports the **A** module (the
correct one), so the paper is unaffected; only the standalone B twin's
forecasts were.

**What the port does.** The port uses each product's own averages for both
trains (`FoulingForecaster.product_averages_`); the defect is not reproduced.
With the defect replicated, the port's B forecasts match the original B
twin's bit for bit, which is how this was diagnosed.

## 2. The data bundle

### 2.1 The raw HX-B export of the research bundle is a half-year export

The file shipped with the code covers January to late June 2019 (508 690 rows)
while the derived B artefacts run to the end of November 2019. The complete
export lives in the project's data bundle; imported, the original code
reproduces the shipped B artefacts from it byte-identically, and the port
matches them at floating-point noise. The truncated copy is kept for the
record; see `data/README.md`.

### 2.2 The shipped artefacts carry a float-parser error of about one ulp

The shipped `clean`, `clean_resample` and `features` files were written by
pandas 1.5, whose default (legacy) float parser reads roughly four percent of
the raw cells one ulp off. pandas ≥ 3 reads the decimals exactly, so the port's
recomputation differs from the artefacts by the artefacts' own error
(`FLOAT_NOISE`, relative ≤ 1e-13). Nothing is tuned: the port reports what it
computes.

## 3. Hybrid research scripts

### 3.1 `cooperative_low` cannot run as written

The script fits the three data-driven reference models on a lagged training
frame `dff_train` that it never defines (it defines `dff_test` only). The name
could only have existed by leaking from an earlier script in the same
interactive session, with whatever split that script had drawn. The port uses
the training split of the lagged features — the line the other four scripts
share. See `docs/hybrid.md`, section 3.

### 3.2 `serial` predicts the KPI, not a residual

The serial script appends the mechanistic batch mean and the diameter lost
per batch to the design matrix and fits the KPI itself. A residual
formulation would be a different model; the port implements the script.

## 4. Properties kept as they are (not bugs, easy to misread)

- **The cone labelled "95 % confidence interval" is the 5th–95th percentile
  band** of the Monte-Carlo paths: the research code takes the percentiles at
  `confidence` and `100 − confidence`, i.e. a 90 % central interval under the
  usual definition. Preserved unchanged (`monte_carlo_forecast`); the labels
  report the number that was passed.
- **The Monte-Carlo paths of `pls_cone.py` are anchored at the predicted value
  at the origin**, not at the actual (`pls_prediction_cone`), whereas
  `monte_carlo_forecast` anchors at the actual. Both are kept as written.
- **`TimeSeriesSplit` folds cut across the concatenated training campaigns**
  (PROTOCOL, section 11): fold boundaries can fall inside a campaign and a
  validation block can be chronologically earlier than its training block.
  Preserved under the behaviour-preserving ruling.
- **The hybrid repeats and the MLP were unseeded** in the research scripts; the
  port seeds every repeat (`seed + k`) and the MLP.
- **SVR at its default tolerance** (`tol = 1e-3`) moves by about 1e-3 when its
  inputs differ by one ulp (the parser issue above); the scikit-learn solver
  itself reproduces the original exactly on identical inputs.
