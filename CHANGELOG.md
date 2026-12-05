# Changelog

All notable changes to `hxfouling` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
semantic versioning. Product and campaign identifiers never appear here.

## [0.1.0] - 2026-12-05

First release: the research code of the fouling-forecasting study as a tested,
parameterised package that runs end to end on synthetic data.

### Phase 1 — the forecasting core

- Behaviour-preserving port of the forecasting module: processing (datetime
  index, metric conversion, dead time, batch time, ten-minute resampling),
  batch features and within-campaign lags, the seeded campaign split, the
  PLS / SVR / GPR grid-searched pipelines, the one-step prediction, the
  single-origin recursive five-step forecast and the Monte-Carlo cone
  (`hxfouling.processing`, `features`, `splitting`, `models`, `forecasting`).
- Forecast-origin guard (`hxfouling.guard`): lags carry batch ids and are
  validated against the origin; `HXF_DISABLE_GUARD=1` only for the proof test.
- Mechanistic pressure-drop core (`hxfouling.mechanistic.hx_pressure`).
- Synthetic raw-schema generator with a planted fouling trend
  (`hxfouling.synthetic`); tracked fixtures under `data/synthetic/`.
- CLI (`hxfouling preprocess | features | train | forecast | regression |
  demo | synthetic | version`), YAML configs, golden regression against the
  original artefacts (`hxfouling.regression`), `docs/PROTOCOL.md`.
- Tooling: uv lock, ruff, strict mypy, pytest with a coverage gate, pre-commit
  guards against proprietary data types and confidential marker strings, CI.

### Phase 2 — experiments, hybrid strategies, cones, diagnostics, release

- Full HX-B raw export imported (the research bundle's copy is a half-year
  export); the original code reproduces the shipped B artefacts from it
  byte-identically and the port at floating-point noise (`data/README.md`).
- Experiments as reproducible, config-driven runners over the package:
  `experiments/forecast_a.py`, `experiments/transfer_a_to_b.py`
  (private exclusion list in a git-ignored config; tracked example with
  placeholder ids). Correct P-Bias by default; `--legacy-pbias` reproduces the
  research script's inflated PLS column, labelled.
- `hxfouling.metrics` (RMSE, P-Bias, the script's shape-dependent P-Bias),
  `hxfouling.evaluation` (per-campaign scoring), `hxfouling.experiment`
  (metrics + figures), `hxfouling.pipeline` (the chain as one call, synthetic
  stand-ins at the raw and resampled levels).
- `hxfouling.hybrid`: the five research strategies — `competitive`,
  `cooperative_high`, `cooperative_high2`, `cooperative_low`, `serial` — as
  `fit` / `predict` classes sharing one seeded split and one mechanistic
  parameter fit; `experiments/hybrid.py` replaces the multiprocessing
  scaffold with `--n-jobs`; `docs/hybrid.md`.
- `hxfouling.cones`: the PLS prediction cone (`FoulingForecaster.simulate_paths`
  exposes the Monte-Carlo paths; the cone is bit-identical to before).
- `hxfouling.diagnostics` behind the optional `diagnostics` extra
  (`uv sync --extra diagnostics`): PCA, scree, Ward clustering without umap;
  umap imported lazily with a clear error when the extra is missing.
- Three notebooks executed on synthetic data (`notebooks/`), outputs stripped.
- README with the story, install and quickstart; `docs/data_dictionary.md`,
  `docs/known-issues.md`, `CITATION.cff`, `CONTRIBUTING.md`; Makefile targets
  `experiment-a`, `experiment-ab`, `hybrid`, `notebooks`, `docs-figure`.
- Corrections recorded: the regression `pbias_script` column now reproduces the
  research script's expression per model (inflated for PLS only); the 80 %
  coverage gate moved from `pytest`'s `addopts` to `make test` and CI so that
  single-file test runs exit on their own merits.

[0.1.0]: https://github.com/joelsansana/hx-fouling-forecasting/releases/tag/v0.1.0
