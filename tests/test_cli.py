"""End-to-end CLI tests on synthetic data (help, synthetic, demo, preprocess -> features -> train -> forecast)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import yaml
from typer.testing import CliRunner

matplotlib.use("Agg")

from hxfouling import io as hxio
from hxfouling.cli import app
from hxfouling.schema import col
from hxfouling.synthetic import make_synthetic_raw

runner = CliRunner()


def test_help_lists_the_seven_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in (
        "preprocess",
        "features",
        "train",
        "forecast",
        "regression",
        "demo",
        "synthetic",
    ):
        assert command in result.output
    assert runner.invoke(app, ["version"]).output.strip() == "0.1.0"


def test_synthetic_writes_a_schema_valid_csv(tmp_path: Path) -> None:
    out = tmp_path / "raw" / "hx_b_raw.csv"
    result = runner.invoke(
        app,
        ["synthetic", "--hx", "B", "--out", str(out), "--n-campaigns", "1", "--n-batches", "3"],
    )
    assert result.exit_code == 0, result.output
    raw = hxio.load_raw_csv(out, "B")
    assert raw["batch id"].max() == 3
    assert "sha256" in result.output


def test_demo_runs_end_to_end_without_display(tmp_path: Path) -> None:
    figure = tmp_path / "demo.png"
    result = runner.invoke(
        app,
        [
            "demo",
            "--hx",
            "A",
            "--mc-runs",
            "100",
            "--n-campaigns",
            "6",
            "--n-batches",
            "12",
            "--n-products",
            "2",
            "--out",
            str(figure),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "synthetic HX-A" in result.output and "elapsed" in result.output
    assert "forecast" in result.output and "mc_median" in result.output
    assert figure.exists() and figure.stat().st_size > 0


def test_cli_pipeline_on_synthetic_data(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.csv"
    raw = make_synthetic_raw(
        "A", seed=0, n_campaigns=5, n_batches=10, n_products=2, batch_minutes=(30, 30)
    )
    hxio.write_csv(raw, raw_path)
    out_dir = tmp_path / "out"
    config = tmp_path / "hx_a.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "hx": "A",
                "raw_path": str(raw_path),
                "artefacts": {
                    "clean": str(out_dir / "Dataset2_HX-A_Coimbra_clean.csv"),
                    "clean_resample": str(out_dir / "Dataset2_HX-A_Coimbra_clean_resample.csv"),
                    "features": str(out_dir / "Dataset2_HX-A_features.csv"),
                },
                "outputs": {"dir": str(out_dir)},
                "forecast": {"mc_runs": 50},
            }
        ),
        encoding="utf-8",
    )
    cfg_args = ["--config", str(config)]

    r = runner.invoke(app, ["preprocess", "--hx", "A", *cfg_args])
    assert r.exit_code == 0, r.output
    resampled = pd.read_csv(out_dir / "Dataset2_HX-A_Coimbra_clean_resample.csv", index_col=0)
    assert resampled[col("A", "campaign id")].nunique() == 5
    assert resampled["batch id"].nunique() == 50  # 5 campaigns x 10 batches
    assert 150 <= len(resampled) <= 200  # 3-4 ten-minute bins per misaligned 30-min batch

    r = runner.invoke(app, ["features", "--hx", "A", *cfg_args])
    assert r.exit_code == 0, r.output
    assert (out_dir / "Dataset2_HX-A_features.csv").exists()

    r = runner.invoke(app, ["train", "--hx", "A", *cfg_args, "--model", "pls", "--no-save"])
    assert r.exit_code == 0, r.output
    assert "CV RMSE" in r.output and "pbias_%_(script_broadcast)" in r.output

    figure = tmp_path / "forecast.png"
    r = runner.invoke(
        app,
        ["forecast", "--hx", "A", *cfg_args, "--model", "pls", "--out", str(figure), "--no-mc"],
    )
    assert r.exit_code == 0, r.output
    assert "origin batch" in r.output and figure.exists()

    r = runner.invoke(
        app,
        [
            "regression",
            "--hx",
            "A",
            *cfg_args,
            "--models",
            "pls",
            "--mc-runs",
            "20",
            "--report",
            str(tmp_path / "reg.md"),
            "--baseline-dir",
            str(tmp_path),
        ],
    )
    assert r.exit_code == 0, r.output
    report = (tmp_path / "reg.md").read_text(encoding="utf-8")
    # a CSV round trip is bit-exact only under pandas' exact float parser (pandas >= 3);
    # the legacy parser of the 2.x line reads ~2 % of cells one ulp off -> FLOAT_NOISE
    assert "OK (bit-exact)" in report or "FLOAT_NOISE" in report
    assert "test campaigns drawn" in report and "### PLS" in report


def test_cli_rejects_train_mismatch_between_flag_and_config(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text(
        "hx: A\nraw_path: r.csv\nartefacts: {clean: a, clean_resample: b, features: c}\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["preprocess", "--hx", "B", "--config", str(config)])
    assert result.exit_code != 0
    assert "HX-A" in str(result.exception)
