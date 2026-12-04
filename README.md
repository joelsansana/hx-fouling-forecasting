# hxfouling — heat-exchanger fouling forecasting

Forecast the fouling KPI (mean pressure drop per batch, ΔP) of a two-train
heat exchanger (HX-A / HX-B) five batches ahead from the product schedule,
with a Monte-Carlo cone, using data-driven models (PLS / SVR / GPR) and a
mechanistic ΔP core.

- Package: `src/hxfouling/` — processing, features, split, models, forecasting, guard, io, synthetic, CLI.
- Protocol: [`docs/PROTOCOL.md`](docs/PROTOCOL.md) — the forecasting protocol exactly as implemented.
- Data: [`data/README.md`](data/README.md) — proprietary plant data are **not distributed**; a synthetic generator is included.

## Quick start

```bash
uv sync                                   # Python >= 3.12 (pinned 3.13)
uv run hxfouling demo --hx A              # synthetic end-to-end run, < 60 s
uv run pytest                             # tests with coverage gate
make check                                # ruff + ruff format + mypy + pytest + id guard
```

## Status

Phase 1: behaviour-preserving port of the research code. The public release
follows in Phase 2.

## License

MIT — see [LICENSE](LICENSE).
