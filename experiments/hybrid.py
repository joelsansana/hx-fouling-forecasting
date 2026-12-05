#!/usr/bin/env python
"""One hybrid strategy, evaluated over repeated random campaign splits (the ``hybrid_model_*.py`` scripts as code).

For each of ``--repeats`` random 20 % campaign splits (drawn from the resampled
frame's campaigns with the shared seeded draw): fit the strategy on the training
campaigns, predict every modelled batch of the test campaigns, and record the
RMSE of every output (mechanistic core, the data-driven references, the
hybrids).  The research scripts did this 30 times over an unseeded loop with
``multiprocessing.cpu_count()`` workers; here every repeat is seeded and the
parallelism is ``--n-jobs``.

Inputs are the resampled frame and the batch features of one train (real: the
configured artefact files; ``--synthetic``: the generator stand-in whose dP
follows the mechanistic core).

Artefacts (``--out``, default ``reports/experiments/hybrid_<variant>``):
``metrics.csv`` (one row per repeat, one column per output), ``summary.md``
(median and quartiles per output), ``figures/rmse_hybrid_<variant>.png``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from hxfouling import io as hxio
from hxfouling.config import load_config
from hxfouling.features import add_lags
from hxfouling.hybrid import DEFAULT_REPEATS, DEFAULT_TEST_FRAC, HYBRID_VARIANTS, repeated_cv
from hxfouling.pipeline import FeatureFrames, synthetic_feature_frames
from hxfouling.regression import frame_to_markdown

_log = logging.getLogger("hybrid")
DEFAULT_CONFIG = Path("configs/hx_a.yaml")
SYNTHETIC_REPEATS = 5
SYNTHETIC_CAMPAIGNS = 8
SYNTHETIC_BATCHES = 20
SYNTHETIC_PRODUCTS = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variant", required=True, choices=sorted(HYBRID_VARIANTS))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="train config")
    parser.add_argument(
        "--out", type=Path, default=None, help="default: reports/experiments/hybrid_<variant>"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help=f"random splits (default: {DEFAULT_REPEATS} on real data, {SYNTHETIC_REPEATS} on synthetic)",
    )
    parser.add_argument("--test-frac", type=float, default=DEFAULT_TEST_FRAC)
    parser.add_argument("--seed", type=int, default=0, help="base seed; repeat k uses seed + k")
    parser.add_argument("--n-jobs", type=int, default=1, help="parallel repeats (1 = sequential)")
    parser.add_argument("--synthetic", action="store_true", help="synthetic stand-in (no files)")
    parser.add_argument("--no-figures", action="store_true", help="write metrics only")
    return parser.parse_args(argv)


def load_frames(config: Path, synthetic: bool, seed: int) -> FeatureFrames:
    """The resampled frame + lagged features of one train, from the config or the stand-in."""
    if synthetic:
        return synthetic_feature_frames(
            load_config(config).hx,
            seed=seed,
            n_campaigns=SYNTHETIC_CAMPAIGNS,
            n_batches=SYNTHETIC_BATCHES,
            n_products=SYNTHETIC_PRODUCTS,
        )
    cfg = load_config(config)
    resampled = pd.read_csv(cfg.artefacts.clean_resample, index_col=0)
    features = hxio.load_features(cfg.artefacts.features)
    return FeatureFrames(
        hx=cfg.hx,
        resampled=resampled,
        features=features,
        lagged=add_lags(features),
    )


def _summary(frame: pd.DataFrame) -> pd.DataFrame:
    q = frame.quantile([0.25, 0.5, 0.75]).T
    q.columns = ["q25", "median", "q75"]
    return q.reset_index(names="output")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")
    started = time.perf_counter()
    frames = load_frames(args.config, args.synthetic, args.seed)
    repeats = args.repeats or (SYNTHETIC_REPEATS if args.synthetic else DEFAULT_REPEATS)
    out = args.out or Path("reports/experiments") / f"hybrid_{args.variant}"
    mode = "synthetic" if args.synthetic else "real"
    _log.info(
        "HX-%s %s: %s over %d repeats (test_frac %g, seed %d, n_jobs %d)",
        frames.hx,
        args.variant,
        mode,
        repeats,
        args.test_frac,
        args.seed,
        args.n_jobs,
    )
    metrics = repeated_cv(
        args.variant,
        frames,
        repeats=repeats,
        test_frac=args.test_frac,
        seed=args.seed,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )
    hxio.write_csv(metrics, out / "metrics.csv", index=False)
    summary = _summary(metrics)
    lines = [
        f"# Hybrid `{args.variant}` — HX-{frames.hx} ({mode})",
        "",
        f"- {repeats} random campaign splits, test_frac {args.test_frac:g}, seed {args.seed} "
        f"(repeat k draws with seed + k), n_jobs {args.n_jobs}.",
        f"- resampled rows {len(frames.resampled)}, modelled batches {len(frames.lagged)} "
        f"over {frames.lagged['CAMPAIGN ID'].nunique()} campaigns.",
        "",
        frame_to_markdown(summary, digits=4),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    if not args.no_figures:
        import matplotlib

        matplotlib.use("Agg")
        from hxfouling.plotting import plot_rmse_boxplot

        figure = plot_rmse_boxplot(
            metrics,
            out / "figures" / f"rmse_hybrid_{args.variant}.png",
            title=f"Hybrid {args.variant} — HX-{frames.hx} ({mode}), {repeats} splits",
        )
        _log.info("wrote %s", figure)
    pd.set_option("display.width", 200)
    print(metrics.head(12).to_string(index=False))
    print(f"wrote {out / 'metrics.csv'}, {out / 'summary.md'} and figures to {out / 'figures'}")
    print(f"elapsed {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
