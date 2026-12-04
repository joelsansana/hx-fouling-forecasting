"""Command line interface: ``hxfouling preprocess | features | train | forecast | regression | demo | synthetic``.

The CLI is the only place besides :mod:`hxfouling.io` that writes files; it
selects the headless matplotlib backend before any figure is produced and
configures logging for the library.
"""

from __future__ import annotations

import logging
import pickle
import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from numpy.typing import NDArray
from sklearn.metrics import root_mean_squared_error

from hxfouling import __version__
from hxfouling import io as hxio
from hxfouling.config import Config, load_config
from hxfouling.features import add_lags, batch_features
from hxfouling.forecasting import ForecastCone, FoulingForecaster, origin_inputs
from hxfouling.guard import check_origin
from hxfouling.plotting import CampaignPlot, plot_campaigns, plot_forecast
from hxfouling.processing import DataProcessor
from hxfouling.regression import (
    ModelReference,
    compare_frames,
    comparison_to_markdown,
    frame_to_markdown,
    max_abs,
)
from hxfouling.schema import CAMPAIGN_ID, TARGET, Hx
from hxfouling.splitting import split_campaigns
from hxfouling.synthetic import make_synthetic_raw

app = typer.Typer(
    help="Heat-exchanger fouling (mean dP) forecasting: processing, features, models, forecasts.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


class HxChoice(StrEnum):
    """Train label."""

    A = "A"
    B = "B"


HxOption = Annotated[
    HxChoice, typer.Option("--hx", help="Heat-exchanger train.", case_sensitive=False)
]
ConfigOption = Annotated[
    Path | None,
    typer.Option(
        "--config", help="YAML config (default: configs/hx_<x>.yaml, paths relative to cwd)."
    ),
]
ModelOption = Annotated[str, typer.Option("--model", help="pls | svr | gpr")]


@app.callback()
def _main(
    verbose: Annotated[bool, typer.Option("--verbose", help="Debug logging.")] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)-7s %(name)s: %(message)s",
    )


def _load(hx: HxChoice, config: Path | None) -> Config:
    cfg = load_config(config or Path("configs") / f"hx_{hx.value.lower()}.yaml")
    if cfg.hx != hx.value:
        msg = f"config is for HX-{cfg.hx} but --hx {hx.value} was given"
        raise ValueError(msg)
    return cfg


def _clean_name(hx: str, suffix: str) -> str:
    return f"Dataset2_HX-{hx}_Coimbra_{suffix}.csv"


def _features_name(hx: str) -> str:
    return f"Dataset2_HX-{hx}_features.csv"


def _origin_for(campaign: pd.DataFrame, horizon: int) -> float:
    """The batch id ``horizon`` rows before the end of the campaign (needs two lags before it)."""
    if len(campaign) < horizon + 2:
        msg = (
            f"campaign has {len(campaign)} rows; a {horizon}-step forecast needs at least "
            f"{horizon + 2} (two lags + horizon)"
        )
        raise ValueError(msg)
    return float(campaign.index[-(horizon + 1)])


def _longest_test_campaign(test: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The test campaign with the most rows (so the origin has two lags before it)."""
    groups = [sub for _, sub in test.groupby(CAMPAIGN_ID, sort=False) if len(sub) >= horizon + 2]
    if not groups:
        msg = f"no test campaign has at least {horizon + 2} rows"
        raise ValueError(msg)
    return max(groups, key=len)


def _pbias(prediction: NDArray[np.float64], actual: NDArray[np.float64]) -> float:
    return float(100.0 * np.sum(prediction - actual) / np.sum(actual))


def _pbias_legacy_broadcast(prediction: NDArray[np.float64], actual: NDArray[np.float64]) -> float:
    """The research script's expression with a (n, 1) prediction: ``sum(pred - actual)`` broadcasts to (n, n)."""
    column = prediction.reshape(-1, 1)
    return float(100.0 * np.sum(column - actual) / np.sum(actual))


def _forecast_table(
    batch_ids: NDArray[np.float64],
    products: NDArray[np.float64],
    path: NDArray[np.float64],
    cone: ForecastCone | None,
    actual: NDArray[np.float64] | None,
) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "step": np.arange(0, len(path)),
            "batch id": batch_ids,
            "product": np.concatenate(([np.nan], products)),
            "forecast": path,
        }
    )
    if cone is not None:
        table["mc_median"] = cone.estimate
        table["mc_lower"] = cone.lower
        table["mc_upper"] = cone.upper
    if actual is not None:
        table["actual"] = actual
    return table


# --------------------------------------------------------------------------- commands
@app.command()
def preprocess(
    hx: HxOption,
    config: ConfigOption = None,
    resample: Annotated[str, typer.Option(help="Resample rule.")] = "10min",
    min_batches: Annotated[int, typer.Option(help="Drop campaigns with fewer batches.")] = 5,
) -> None:
    """Raw export -> clean + resampled CSVs (written to the configured outputs dir)."""
    cfg = _load(hx, config)
    raw = hxio.load_raw_csv(cfg.raw_path, cfg.hx)
    proc = DataProcessor(raw, cfg.hx)
    resampled = proc.preprocess(resample=resample, min_batches=min_batches)
    clean_path = hxio.write_csv(proc.clean_frame(), cfg.outputs.dir / _clean_name(cfg.hx, "clean"))
    resample_path = hxio.write_csv(
        resampled, cfg.outputs.dir / _clean_name(cfg.hx, "clean_resample")
    )
    typer.echo(
        f"raw {len(raw)} rows -> clean {len(proc.clean_frame())} rows -> resampled {len(resampled)} rows"
    )
    typer.echo(f"wrote {clean_path}\nwrote {resample_path}")


@app.command()
def features(
    hx: HxOption,
    config: ConfigOption = None,
    resampled: Annotated[
        Path | None,
        typer.Option("--resampled", help="Resampled CSV (default: config artefact path)."),
    ] = None,
) -> None:
    """Resampled frame -> batch-level features CSV."""
    cfg = _load(hx, config)
    frame = pd.read_csv(resampled or cfg.artefacts.clean_resample, index_col=0)
    feats = batch_features(frame, cfg.hx)
    out = hxio.write_csv(feats, cfg.outputs.dir / _features_name(cfg.hx))
    typer.echo(f"{len(frame)} resampled rows -> {len(feats)} batches x {feats.shape[1]} features")
    typer.echo(f"wrote {out}")


def _fit_from_config(
    cfg: Config, model: str, features_path: Path | None = None
) -> tuple[FoulingForecaster, pd.DataFrame, pd.DataFrame]:
    feats = hxio.load_features(features_path or cfg.artefacts.features)
    lagged = add_lags(feats)
    train, test, _ = split_campaigns(lagged, cfg.split.test_frac, cfg.split.seed)
    fc = FoulingForecaster(cfg.hx, n_jobs=cfg.model.n_jobs).fit(train, model)
    return fc, train, test


@app.command()
def train(
    hx: HxOption,
    config: ConfigOption = None,
    model: Annotated[str, typer.Option("--model", help="pls | svr | gpr")] = "pls",
    features_path: Annotated[Path | None, typer.Option("--features")] = None,
    save: Annotated[bool, typer.Option("--save/--no-save")] = True,
) -> None:
    """Fit a model on the seed-42 training split and report test-campaign prediction metrics."""
    cfg = _load(hx, config)
    model = model or cfg.model.name
    if model not in {"pls", "svr", "gpr"}:
        raise typer.BadParameter("model must be pls, svr or gpr")
    fc, train, test = _fit_from_config(cfg, model, features_path)
    typer.echo(
        f"fitted {model} on {len(train)} rows; CV RMSE {fc.rmse_cv_:.4f}; best {fc.best_params_}"
    )
    rows = []
    for campaign, sub in test.groupby(CAMPAIGN_ID, sort=False):
        actual = sub[TARGET].to_numpy(dtype=float)
        pred = fc.predict(sub)
        rows.append(
            {
                "campaign": campaign,
                "batches": len(sub),
                "rmse": root_mean_squared_error(actual, pred),
                "pbias_%": _pbias(pred, actual),
                "pbias_%_(script_broadcast)": _pbias_legacy_broadcast(pred, actual),
            }
        )
    typer.echo(pd.DataFrame(rows).to_string(index=False))
    if save:
        path = cfg.outputs.dir / f"model_{cfg.hx.lower()}_{model}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(fc, fh)
        typer.echo(f"saved {path}")


@app.command()
def forecast(
    hx: HxOption,
    config: ConfigOption = None,
    model: Annotated[str, typer.Option("--model", help="pls | svr | gpr")] = "pls",
    campaign_id: Annotated[float | None, typer.Option("--campaign")] = None,
    origin_batch_id: Annotated[float | None, typer.Option("--origin")] = None,
    horizon: Annotated[int | None, typer.Option("--horizon")] = None,
    mc_runs: Annotated[int | None, typer.Option("--mc-runs")] = None,
    no_mc: Annotated[bool, typer.Option("--no-mc")] = False,
    model_path: Annotated[
        Path | None, typer.Option("--model-path", help="Load a pickled forecaster.")
    ] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Figure path.")] = None,
) -> None:
    """Recursive 5-step forecast + Monte-Carlo cone from one origin of one test campaign."""
    import matplotlib

    matplotlib.use("Agg")
    cfg = _load(hx, config)
    horizon = horizon or cfg.forecast.horizon
    if model_path is not None:
        with model_path.open("rb") as fh:
            fc: FoulingForecaster = pickle.load(fh)  # pickle is only ever pointed at our own files
        feats = hxio.load_features(cfg.artefacts.features)
        test = add_lags(feats)
        test = test[
            test[CAMPAIGN_ID].isin(split_campaigns(test, cfg.split.test_frac, cfg.split.seed)[2])
        ]
    else:
        fc, _, test = _fit_from_config(cfg, model or cfg.model.name)
    if campaign_id is not None:
        chosen = float(campaign_id)
        campaign = test[test[CAMPAIGN_ID] == chosen]
        if campaign.empty:
            raise typer.BadParameter(f"campaign {chosen:g} is not a test campaign")
    else:
        campaign = _longest_test_campaign(test, horizon)
        chosen = float(campaign[CAMPAIGN_ID].iloc[0])
    origin = (
        float(origin_batch_id) if origin_batch_id is not None else _origin_for(campaign, horizon)
    )
    check_origin(campaign.loc[campaign.index <= origin], origin)
    products, lags = origin_inputs(campaign, origin, horizon)
    path = fc.forecast(products, lags, origin)
    cone = (
        None
        if no_mc
        else fc.monte_carlo_forecast(
            products,
            lags,
            origin,
            runs=mc_runs or cfg.forecast.mc_runs,
            confidence=cfg.forecast.confidence,
            random_state=cfg.forecast.seed,
        )
    )
    horizon_ids = campaign.loc[campaign.index > origin].index.to_numpy(dtype=float)[:horizon]
    actual = (
        campaign[TARGET].to_numpy(dtype=float)[-(len(horizon_ids) + 1) :]
        if len(horizon_ids)
        else None
    )
    table = _forecast_table(np.concatenate(([origin], horizon_ids)), products, path, cone, actual)
    typer.echo(f"HX-{cfg.hx} campaign {chosen:g}; origin batch {origin:g}; lags {lags.to_list()}")
    typer.echo(table.to_string(index=False))
    figure = out or cfg.outputs.dir / f"forecast_{cfg.hx.lower()}.png"
    plot_forecast(
        cfg.hx,
        chosen,
        campaign.index.to_numpy(dtype=float),
        campaign[TARGET].to_numpy(dtype=float),
        origin,
        horizon_ids,
        path,
        cone,
        figure,
    )
    typer.echo(f"wrote {figure}")


@app.command()
def regression(
    hx: HxOption,
    config: ConfigOption = None,
    models: Annotated[
        str, typer.Option("--models", help="Comma-separated subset of pls,svr,gpr.")
    ] = "pls,svr,gpr",
    mc_runs: Annotated[int, typer.Option("--mc-runs")] = 1000,
    skip_models: Annotated[
        bool, typer.Option("--skip-models", help="Artefact chain only.")
    ] = False,
    baseline_dir: Annotated[
        Path, typer.Option("--baseline-dir", help="Original-code replay JSONs.")
    ] = Path("reports"),
    report: Annotated[Path | None, typer.Option("--report")] = None,
    features_source: Annotated[
        str,
        typer.Option(
            "--features-source",
            help="'shipped': model stage reads the original features CSV (the research script's input); "
            "'port': the features recomputed above.",
        ),
    ] = "shipped",
) -> None:
    """Golden regression: reproduce the original artefacts and the original script's model metrics."""
    cfg = _load(hx, config)
    if features_source not in {"shipped", "port"}:
        raise typer.BadParameter("--features-source must be 'shipped' or 'port'")
    report_path = report or Path("reports") / f"regression_{cfg.hx.lower()}.md"
    typer.echo(
        _run_regression(
            cfg, models, mc_runs, skip_models, baseline_dir, report_path, features_source
        )
    )


def _run_regression(
    cfg: Config,
    models: str,
    mc_runs: int,
    skip_models: bool,
    baseline_dir: Path,
    report_path: Path,
    features_source: str = "shipped",
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    started = time.perf_counter()
    hx = cfg.hx
    out_dir = cfg.outputs.dir
    sections: list[str] = [f"# Golden regression — HX-{hx}", ""]
    sections.append(
        f"Config: raw `{cfg.raw_path}`; split test_frac={cfg.split.test_frac}, seed={cfg.split.seed}."
    )
    sections.append("")

    raw = hxio.load_raw_csv(cfg.raw_path, hx)
    proc = DataProcessor(raw, hx)
    resampled = proc.preprocess()
    clean = proc.clean_frame()
    feats = batch_features(resampled, hx)
    written = [
        hxio.write_csv(clean, out_dir / _clean_name(hx, "clean")),
        hxio.write_csv(resampled, out_dir / _clean_name(hx, "clean_resample")),
        hxio.write_csv(feats, out_dir / _features_name(hx)),
    ]
    sections.append("Port artefacts written: " + ", ".join(f"`{p}`" for p in written))
    sections.append("")

    # ---- artefact comparison
    sections.append("## 1. Artefact chain vs the original artefacts")
    sections.append("")
    targets: list[tuple[str, pd.DataFrame, Path]] = [
        ("clean", clean, cfg.artefacts.clean),
        ("clean_resample", resampled, cfg.artefacts.clean_resample),
        ("features", feats, cfg.artefacts.features),
    ]
    statuses: list[str] = []
    for name, port, ref_path in targets:
        shipped = pd.read_csv(ref_path, index_col=0)
        cmp = compare_frames(port, shipped, f"{name} — port vs shipped `{ref_path.name}`")
        sections.append(comparison_to_markdown(cmp))
        statuses.append(f"{name}: {cmp.status}")
        rerun_dir = cfg.reference_rerun.dir
        if rerun_dir is not None and (rerun_dir / ref_path.name).is_file():
            rerun = pd.read_csv(rerun_dir / ref_path.name, index_col=0)
            cmp_rerun = compare_frames(
                port, rerun, f"{name} — port vs original-code rerun `{ref_path.name}`"
            )
            sections.append(comparison_to_markdown(cmp_rerun))
            statuses.append(f"{name} (vs rerun): {cmp_rerun.status}")
    sections.append(f"Summary: {'; '.join(statuses)}")
    sections.append("")

    # ---- split (model-stage input: the shipped features CSV by default, as the research script)
    if features_source == "shipped":
        model_feats = hxio.load_features(cfg.artefacts.features)
        source_line = (
            f"- model-stage input: the shipped features CSV `{cfg.artefacts.features}` "
            f"({len(model_feats)} batches) — the research script's own input."
        )
    else:
        model_feats = feats
        source_line = (
            f"- model-stage input: the features recomputed above ({len(model_feats)} batches)."
        )
    lagged = add_lags(model_feats)
    train, test, test_ids = split_campaigns(lagged, cfg.split.test_frac, cfg.split.seed)
    frame_order = test[CAMPAIGN_ID].unique().tolist()
    sections.append("## 2. Campaign split")
    sections.append("")
    sections.append(source_line)
    sections.append(
        f"- lagged feature rows: {len(lagged)} over {lagged[CAMPAIGN_ID].nunique()} campaigns "
        f"(max campaign id {lagged[CAMPAIGN_ID].max():g}); train {len(train)} rows / test {len(test)} rows."
    )
    sections.append(
        f"- test campaigns drawn: **{len(test_ids)}** (frame order: {', '.join(f'{c:g}' for c in frame_order)})."
    )
    sections.append("")

    if skip_models:
        _write_report(report_path, sections, started)
        return f"wrote {report_path} (artefact chain only)"

    # ---- models
    sections.append("## 3. Model stage vs the original script replay")
    sections.append("")
    sections.append(
        "`pbias` is computed correctly here (flat prediction); `pbias (script)` reproduces the research "
        "script's expression, whose (n, 1) PLS prediction broadcasts against the (n,) actuals and inflates "
        "the PLS values by n batches — the SVR/GPR predictions are already flat. Compare `pbias (script)` "
        "with the paper's `metrics_prediction_<x>.png`."
    )
    sections.append("")
    horizon = cfg.forecast.horizon
    for model in [m.strip() for m in models.split(",") if m.strip()]:
        fc = FoulingForecaster(hx, n_jobs=cfg.model.n_jobs).fit(train, model)
        reference = ModelReference.load(baseline_dir / f"baseline_model_{hx}_{model}.json")
        rows: list[dict[str, Any]] = []
        plot_rows: list[CampaignPlot] = []
        skipped: list[float] = []
        for campaign in frame_order:
            sub = test[test[CAMPAIGN_ID] == campaign]
            if len(sub) < horizon + 2:
                skipped.append(float(campaign))
                continue
            actual = sub[TARGET].to_numpy(dtype=float)
            pred = fc.predict(sub)
            origin = _origin_for(sub, horizon)
            products, lags = origin_inputs(sub, origin, horizon)
            path = fc.forecast(products, lags, origin)
            cone = fc.monte_carlo_forecast(
                products,
                lags,
                origin,
                runs=mc_runs,
                confidence=cfg.forecast.confidence,
                random_state=cfg.forecast.seed,
            )
            rec: dict[str, Any] = {
                "campaign": campaign,
                "n": len(sub),
                "rmse": root_mean_squared_error(actual, pred),
                "pbias": _pbias(pred, actual),
                "pbias_script": _pbias_legacy_broadcast(pred, actual),
                "rmse_fc": root_mean_squared_error(actual[-horizon:], path[1:]),
                "pbias_fc": _pbias(path[1:], actual[-horizon:]),
                "cone_width_mean": float(np.mean(cone.upper - cone.lower)),
            }
            if reference is not None and campaign in reference.campaigns:
                ref = reference.campaigns[campaign]
                rec["d_pred_vs_orig"] = max_abs(pred, np.asarray(ref["y_pred"], dtype=float))
                rec["d_forecast_vs_orig"] = max_abs(
                    path, np.asarray(ref["y_forecast"], dtype=float)
                )
                rec["d_rmse_vs_orig"] = float(rec["rmse"] - float(ref["rmse_pred"]))
                rec["d_pbias_vs_orig"] = float(rec["pbias"] - float(ref["pbias_pred"]))
                rec["d_pbias_script_vs_orig"] = float(
                    rec["pbias_script"] - float(ref["pbias_pred_script"])
                )
            rows.append(rec)
            plot_rows.append(
                CampaignPlot(campaign_id=float(campaign), actual=actual, prediction=pred)
            )
        table = pd.DataFrame(rows)
        sections.append(f"### {model.upper()}")
        sections.append("")
        cv_line = f"- CV RMSE {fc.rmse_cv_:.4f}; best parameters {fc.best_params_}."
        if reference is not None and reference.rmse_cv is not None:
            cv_line += " Original replay CV RMSE is not stored (only best params were printed); best params match is checked via the forecast deltas."
        sections.append(cv_line)
        sections.append("")
        if skipped:
            sections.append(
                f"- skipped campaigns with fewer than {horizon + 2} rows (no two lags before the origin): "
                + ", ".join(f"{c:g}" for c in skipped)
            )
            sections.append("")
        sections.append(frame_to_markdown(table))
        sections.append("")
        summary = pd.DataFrame(
            {
                "stat": ["min", "median", "max"],
                "rmse": [table["rmse"].min(), table["rmse"].median(), table["rmse"].max()],
                "pbias": [table["pbias"].min(), table["pbias"].median(), table["pbias"].max()],
                "pbias_script": [
                    table["pbias_script"].min(),
                    table["pbias_script"].median(),
                    table["pbias_script"].max(),
                ],
                "rmse_fc": [
                    table["rmse_fc"].min(),
                    table["rmse_fc"].median(),
                    table["rmse_fc"].max(),
                ],
                "pbias_fc": [
                    table["pbias_fc"].min(),
                    table["pbias_fc"].median(),
                    table["pbias_fc"].max(),
                ],
            }
        )
        sections.append(
            "Box-plot summary (compare with `metrics_prediction_<x>.png` / `metrics_forecasting_<x>.png`):"
        )
        sections.append("")
        sections.append(frame_to_markdown(summary))
        sections.append("")
        if "d_pred_vs_orig" in table:
            worst = table[["d_pred_vs_orig", "d_forecast_vs_orig"]].max()
            sections.append(
                f"- Largest abs(port - original replay): prediction {worst['d_pred_vs_orig']:.3e}, "
                f"deterministic forecast {worst['d_forecast_vs_orig']:.3e}."
            )
        else:
            sections.append(
                "- No original replay JSON found under `--baseline-dir`; numeric model comparison skipped."
            )
        fig = plot_campaigns(
            hx, plot_rows, out_dir / f"regression_prediction_{hx.lower()}_{model}.png"
        )
        sections.append(f"- Figure: `{fig}`")
        sections.append("")
    _write_report(report_path, sections, started)
    return f"wrote {report_path} in {time.perf_counter() - started:.1f} s"


def _write_report(report_path: Path, sections: list[str], started: float) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(sections)
    if not body.endswith("\n"):
        body += "\n"
    body += f"\n_Elapsed {time.perf_counter() - started:.1f} s._\n"
    report_path.write_text(body, encoding="utf-8")


@app.command()
def demo(
    hx: HxOption,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    mc_runs: Annotated[int, typer.Option("--mc-runs")] = 1000,
    n_campaigns: Annotated[int, typer.Option("--n-campaigns")] = 8,
    n_batches: Annotated[int, typer.Option("--n-batches")] = 20,
    n_products: Annotated[int, typer.Option("--n-products")] = 4,
    out: Annotated[Path, typer.Option("--out", help="Figure path.")] = Path(
        "reports/demo_forecast.png"
    ),
    no_plot: Annotated[bool, typer.Option("--no-plot")] = False,
) -> None:
    """End-to-end run on synthetic data: preprocess -> features -> split -> PLS -> 5-step forecast + cone."""
    started = time.perf_counter()
    label: Hx = hx.value
    raw = make_synthetic_raw(
        label, seed=seed, n_campaigns=n_campaigns, n_batches=n_batches, n_products=n_products
    )
    resampled = DataProcessor(raw, label).preprocess()
    feats = batch_features(resampled, label)
    lagged = add_lags(feats)
    train, test, _ = split_campaigns(lagged)
    fc = FoulingForecaster(label).fit(train, "pls")
    horizon = 5
    campaign = _longest_test_campaign(test, horizon)
    chosen = float(campaign[CAMPAIGN_ID].iloc[0])
    origin = _origin_for(campaign, horizon)
    products, lags = origin_inputs(campaign, origin, horizon)
    path = fc.forecast(products, lags, origin)
    cone = fc.monte_carlo_forecast(
        products, lags, origin, runs=mc_runs, confidence=95.0, random_state=seed
    )
    horizon_ids = campaign.loc[campaign.index > origin].index.to_numpy(dtype=float)[:horizon]
    actual = campaign[TARGET].to_numpy(dtype=float)[
        -(len(horizon_ids) + 1) :
    ]  # origin value + horizon
    typer.echo(
        f"synthetic HX-{label}: {len(raw)} raw rows -> {len(resampled)} resampled -> {len(feats)} batches; "
        f"PLS CV RMSE {fc.rmse_cv_:.3f} ({fc.best_params_}); test campaign {chosen:g}, origin batch {origin:g}"
    )
    typer.echo(
        _forecast_table(
            np.concatenate(([origin], horizon_ids)), products, path, cone, actual
        ).to_string(index=False)
    )
    if not no_plot:
        import matplotlib

        matplotlib.use("Agg")
        plot_forecast(
            label,
            float(chosen),
            campaign.index.to_numpy(dtype=float),
            campaign[TARGET].to_numpy(dtype=float),
            origin,
            horizon_ids,
            path,
            cone,
            out,
            title=f"Synthetic HX-{label}: 5-step recursive forecast with {mc_runs}-run MC cone",
        )
        typer.echo(f"wrote {out}")
    typer.echo(f"elapsed {time.perf_counter() - started:.1f} s")


@app.command()
def synthetic(
    hx: HxOption,
    out: Annotated[Path, typer.Option("--out", help="CSV to write.")] = Path(
        "data/synthetic/hx_raw.csv"
    ),
    seed: Annotated[int, typer.Option("--seed")] = 0,
    n_campaigns: Annotated[int, typer.Option("--n-campaigns")] = 2,
    n_batches: Annotated[int, typer.Option("--n-batches")] = 6,
    n_products: Annotated[int, typer.Option("--n-products")] = 3,
    batch_min_minutes: Annotated[int, typer.Option("--batch-min-minutes")] = 30,
    batch_max_minutes: Annotated[int, typer.Option("--batch-max-minutes")] = 30,
) -> None:
    """Write a synthetic raw-schema CSV (tracked fixtures under data/synthetic/)."""
    label: Hx = hx.value
    raw = make_synthetic_raw(
        label,
        seed=seed,
        n_campaigns=n_campaigns,
        n_batches=n_batches,
        n_products=n_products,
        batch_minutes=(batch_min_minutes, batch_max_minutes),
    )
    path = hxio.write_csv(raw, out)
    typer.echo(
        f"wrote {path} ({len(raw)} rows, {raw['batch id'].max()} batches, sha256 {hxio.sha256(path)})"
    )


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


__all__ = ["app"]


if __name__ == "__main__":  # pragma: no cover
    app()
