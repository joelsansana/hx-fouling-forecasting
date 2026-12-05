#!/usr/bin/env python
"""A -> B transfer experiment: the research script ``script_fouling_forecasting_A_to_B.py`` as code.

Fit each model on *every* campaign of one train's batch features and score it
on another's (the test train's campaigns listed under ``exclude_campaigns`` in
the config are dropped before the lags are added).  Same per-model loop as
``forecast_a.py``: one-step prediction, five-step recursive forecast, Monte-Carlo
cone, RMSE and P-Bias per test campaign.

The config is private: copy ``configs/transfer_a_to_b.example.yaml`` to
``configs/private/transfer_a_to_b.yaml`` (git-ignored) and fill in the real
exclusion list.  ``--synthetic`` runs a synthetic A -> synthetic B stand-in
and needs no config.

Artefacts: ``reports/experiments/transfer_a_to_b/{metrics.csv, figures/*.png, summary.md}``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from hxfouling import io as hxio
from hxfouling.config import TransferConfig, load_transfer_config
from hxfouling.evaluation import DEFAULT_CONFIDENCE, DEFAULT_HORIZON, DEFAULT_MC_RUNS
from hxfouling.experiment import run_forecasting_experiment
from hxfouling.features import add_lags
from hxfouling.pipeline import synthetic_pipeline
from hxfouling.schema import CAMPAIGN_ID, Hx

_log = logging.getLogger("transfer_a_to_b")
DEFAULT_CONFIG = Path("configs/private/transfer_a_to_b.yaml")
DEFAULT_OUT = Path("reports/experiments") / Path(__file__).stem
SYNTHETIC_TRAIN_CAMPAIGNS = 8
# the test side is smaller so the synthetic stand-in (every campaign scored, MC cone
# per campaign and model) finishes well under the two-minute notebook budget
SYNTHETIC_TEST_CAMPAIGNS = 4
SYNTHETIC_BATCHES = 20
SYNTHETIC_PRODUCTS = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="transfer config")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (default: config / reports/experiments)",
    )
    parser.add_argument(
        "--models", default=None, help="comma-separated subset of pls,svr,gpr (default: config)"
    )
    parser.add_argument(
        "--mc-runs", type=int, default=DEFAULT_MC_RUNS, help="Monte-Carlo runs per cone"
    )
    parser.add_argument("--seed", type=int, default=0, help="Monte-Carlo / synthetic seed")
    parser.add_argument("--n-jobs", type=int, default=1, help="grid-search parallelism")
    parser.add_argument(
        "--legacy-pbias",
        action="store_true",
        help="box plots show the research script's P-Bias (PLS inflated by n), labelled",
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="synthetic A -> synthetic B stand-in (no config)"
    )
    parser.add_argument("--no-figures", action="store_true", help="write metrics only")
    return parser.parse_args(argv)


def _side(hx: Hx, features: pd.DataFrame, exclude: list[float]) -> pd.DataFrame:
    """Drop the excluded campaigns, then add the lags (the research script's order)."""
    kept = features.loc[~features[CAMPAIGN_ID].isin(exclude)]
    if exclude:
        _log.info(
            "HX-%s: dropped %d excluded campaign(s) from %d rows", hx, len(exclude), len(features)
        )
    return add_lags(kept)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    started = time.perf_counter()
    if args.synthetic:
        train_hx: Hx = "A"
        test_hx: Hx = "B"
        train = synthetic_pipeline(
            train_hx,
            seed=args.seed,
            n_campaigns=SYNTHETIC_TRAIN_CAMPAIGNS,
            n_batches=SYNTHETIC_BATCHES,
            n_products=SYNTHETIC_PRODUCTS,
        ).lagged
        test = synthetic_pipeline(
            test_hx,
            seed=args.seed + 1,
            n_campaigns=SYNTHETIC_TEST_CAMPAIGNS,
            n_batches=SYNTHETIC_BATCHES,
            n_products=SYNTHETIC_PRODUCTS,
        ).lagged
        models = (args.models or "pls,svr,gpr").split(",")
        horizon, confidence, out = DEFAULT_HORIZON, DEFAULT_CONFIDENCE, args.out or DEFAULT_OUT
    else:
        cfg: TransferConfig = load_transfer_config(args.config)
        train_hx, test_hx = cfg.train.hx, cfg.test.hx
        train = _side(train_hx, hxio.load_features(cfg.train.features), cfg.train.exclude_campaigns)
        test = _side(test_hx, hxio.load_features(cfg.test.features), cfg.test.exclude_campaigns)
        models = [
            m.strip() for m in (args.models.split(",") if args.models else cfg.models) if m.strip()
        ]
        horizon, confidence, out = (
            cfg.forecast.horizon,
            cfg.forecast.confidence,
            args.out or cfg.outputs.dir,
        )
    _log.info(
        "HX-%s -> HX-%s: %d train rows / %d test rows over %d test campaigns",
        train_hx,
        test_hx,
        len(train),
        len(test),
        test[CAMPAIGN_ID].nunique(),
    )
    metrics = run_forecasting_experiment(
        train,
        test,
        models,
        out_dir=out,
        hx=test_hx,
        horizon=horizon,
        mc_runs=args.mc_runs,
        confidence=confidence,
        seed=args.seed,
        n_jobs=args.n_jobs,
        legacy_pbias=args.legacy_pbias,
        figures=not args.no_figures,
        title=f"Transfer HX-{train_hx} -> HX-{test_hx}",
    )
    pd.set_option("display.width", 200)
    print(metrics.head(12).to_string(index=False))
    print(f"wrote {out / 'metrics.csv'} and figures to {out / 'figures'}")
    print(f"elapsed {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
