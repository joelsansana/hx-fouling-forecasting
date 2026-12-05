#!/usr/bin/env python
"""Forecasting experiment on one train: the research script ``script_fouling_forecasting.py`` as code.

Load the batch features -> add the two within-campaign lags -> draw the test
campaigns with the configured split (30 % of the largest campaign id, seed 42)
-> for each of PLS / SVR / GPR: fit on the training campaigns, one-step
prediction, five-step recursive forecast and Monte-Carlo cone on every test
campaign -> RMSE and P-Bias per campaign.

Artefacts (under ``--out``, default ``reports/experiments/forecast_a``):
``metrics.csv``, ``figures/<model>_prediction.png``, ``figures/<model>_forecast.png``,
``figures/metrics_prediction.png``, ``figures/metrics_forecasting.png``, ``summary.md``.

By default every P-Bias is the correct one. ``--legacy-pbias`` makes the box
plots show the research script's value (the PLS column is ``n`` times too
large; see docs/known-issues.md) for comparison with the paper's figure.
``--synthetic`` runs the same pipeline on the synthetic generator instead of
the configured feature file.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from hxfouling import io as hxio
from hxfouling.config import Config, load_config
from hxfouling.evaluation import DEFAULT_MC_RUNS
from hxfouling.experiment import run_forecasting_experiment
from hxfouling.features import add_lags
from hxfouling.pipeline import synthetic_pipeline
from hxfouling.splitting import split_campaigns

_log = logging.getLogger("forecast_a")
DEFAULT_CONFIG = Path("configs/hx_a.yaml")
DEFAULT_OUT = Path("reports/experiments") / Path(__file__).stem
SYNTHETIC_CAMPAIGNS = 8
SYNTHETIC_BATCHES = 20
SYNTHETIC_PRODUCTS = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="train config (default: %(default)s)"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument(
        "--models", default="pls,svr,gpr", help="comma-separated subset of pls,svr,gpr"
    )
    parser.add_argument(
        "--mc-runs", type=int, default=DEFAULT_MC_RUNS, help="Monte-Carlo runs per cone"
    )
    parser.add_argument("--seed", type=int, default=0, help="Monte-Carlo seed")
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="campaign split seed (default: the config's, 42 for the paper)",
    )
    parser.add_argument("--n-jobs", type=int, default=1, help="grid-search parallelism")
    parser.add_argument(
        "--legacy-pbias",
        action="store_true",
        help="box plots show the research script's P-Bias (PLS inflated by n), labelled",
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="run on synthetic data instead of the files"
    )
    parser.add_argument("--no-figures", action="store_true", help="write metrics only")
    return parser.parse_args(argv)


def load_frames(cfg: Config, synthetic: bool, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(train, test)`` lagged feature frames: the configured feature file or a synthetic stand-in."""
    if synthetic:
        frames = synthetic_pipeline(
            cfg.hx,
            seed=seed,
            n_campaigns=SYNTHETIC_CAMPAIGNS,
            n_batches=SYNTHETIC_BATCHES,
            n_products=SYNTHETIC_PRODUCTS,
        )
        lagged = frames.lagged
    else:
        lagged = add_lags(hxio.load_features(cfg.artefacts.features))
    return split_campaigns(lagged, cfg.split.test_frac, cfg.split.seed)[:2]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    started = time.perf_counter()
    cfg = load_config(args.config)
    if args.split_seed is not None:
        cfg = cfg.model_copy(
            update={"split": cfg.split.model_copy(update={"seed": args.split_seed})}
        )
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    train, test = load_frames(cfg, args.synthetic, args.seed)
    mode = "synthetic" if args.synthetic else f"{cfg.artefacts.features}"
    _log.info("HX-%s: %s; %d train rows / %d test rows", cfg.hx, mode, len(train), len(test))
    metrics = run_forecasting_experiment(
        train,
        test,
        models,
        out_dir=args.out,
        hx=cfg.hx,
        horizon=cfg.forecast.horizon,
        mc_runs=args.mc_runs,
        confidence=cfg.forecast.confidence,
        seed=args.seed,
        n_jobs=args.n_jobs,
        legacy_pbias=args.legacy_pbias,
        figures=not args.no_figures,
    )
    pd.set_option("display.width", 200)
    print(metrics.head(12).to_string(index=False))
    print(f"wrote {args.out / 'metrics.csv'} and figures to {args.out / 'figures'}")
    print(f"elapsed {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
