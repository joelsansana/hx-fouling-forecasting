"""Config loading (pydantic) and the regression comparison helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hxfouling.config import Config, load_config
from hxfouling.regression import (
    STATUS_MISMATCH,
    STATUS_NOISE,
    STATUS_OK,
    STATUS_ROWS,
    compare_frames,
    comparison_to_markdown,
    frame_to_markdown,
    max_abs,
)


def test_load_repository_configs_and_resolve_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    for hx in ("a", "b"):
        cfg = load_config(root / "configs" / f"hx_{hx}.yaml", base=root)
        assert cfg.hx == hx.upper()
        assert cfg.raw_path.is_absolute()
        assert cfg.artefacts.features.name == f"Dataset2_HX-{hx.upper()}_features.csv"
        assert cfg.split.seed == 42 and cfg.split.test_frac == 0.3
        assert cfg.forecast.horizon == 5 and cfg.model.name == "pls"
        assert cfg.reference_rerun.dir is not None and cfg.reference_rerun.dir.is_absolute()
        if cfg.artefacts.clean.exists():
            # the proprietary exports are present on this machine: every configured file must be
            assert cfg.raw_path.exists()
            assert cfg.artefacts.clean.exists()
            assert cfg.artefacts.clean_resample.exists()
            assert cfg.artefacts.features.exists()


def test_config_rejects_unknown_train_and_extra_keys(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "hx: C\nraw_path: x.csv\nartefacts: {clean: a, clean_resample: b, features: c}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="hx"):
        load_config(bad)
    extra = tmp_path / "extra.yaml"
    extra.write_text(
        "hx: A\nraw_path: x.csv\nartefacts: {clean: a, clean_resample: b, features: c}\nfoo: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="extra"):
        load_config(extra)
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_config_defaults(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("hx: B\nraw_path: r.csv\nartefacts: {clean: a, clean_resample: b, features: c}\n")
    cfg = load_config(p, base=tmp_path)
    assert isinstance(cfg, Config)
    assert cfg.raw_path == tmp_path / "r.csv"
    assert cfg.outputs.dir == tmp_path / "reports"
    assert cfg.reference_rerun.dir is None


def _frame(n: int, offset: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {"a": np.arange(n, dtype=float) + offset, "b": rng.normal(size=n) + offset},
        index=pd.Index(np.arange(n, dtype=float) * 10, name="batch id"),
    )


def test_compare_frames_bit_exact() -> None:
    f = _frame(5)
    cmp = compare_frames(f, f.copy(), "x")
    assert cmp.status == STATUS_OK and cmp.max_abs_overall == 0.0 and cmp.index_equal_overlap


def test_compare_frames_float_noise_and_mismatch() -> None:
    f = _frame(5)
    noisy = f.copy()
    noisy.loc[2.0 * 10, "a"] = np.nextafter(f.loc[20.0, "a"], np.inf)
    cmp = compare_frames(f, noisy, "x")
    assert cmp.status == STATUS_NOISE and 0 < cmp.max_abs_overall < 1e-9
    bad = f.copy()
    bad.loc[20.0, "b"] += 0.5
    cmp = compare_frames(f, bad, "x")
    assert cmp.status == STATUS_MISMATCH and cmp.max_abs_overall == pytest.approx(0.5)
    text = comparison_to_markdown(cmp)
    assert "MISMATCH" in text and "| b |" in text


def test_compare_frames_row_count_mismatch_reports_prefix_and_overlap() -> None:
    f = _frame(10)
    cmp = compare_frames(f.iloc[:6], f, "x")
    assert cmp.status == STATUS_ROWS
    assert cmp.rows_overlap == 6 and cmp.prefix_of_reference is True
    assert cmp.max_abs_overall == 0.0  # identical on the overlap
    shifted = f.copy()
    shifted.index = shifted.index + 100.0
    cmp = compare_frames(shifted.iloc[:3], f, "y")
    assert cmp.rows_overlap == 0 and cmp.prefix_of_reference is False


def test_compare_frames_column_differences_are_listed() -> None:
    f = _frame(4)
    g = f.rename(columns={"b": "c"})
    cmp = compare_frames(f, g, "x")
    assert cmp.cols_set_equal is False and cmp.only_in_port == ["b"] and cmp.only_in_ref == ["c"]
    assert cmp.status == STATUS_OK  # the shared column is identical


def test_compare_frames_aligns_a_datetime_index_with_a_string_index() -> None:
    # the port holds a DatetimeIndex; a reference read from CSV has string timestamps
    stamps = pd.date_range("2019-01-01", periods=6, freq="10min")
    port = pd.DataFrame({"v": np.arange(6.0)}, index=pd.DatetimeIndex(stamps, name="TS"))
    reference = port.copy()
    reference.index = pd.Index([str(s) for s in stamps], name="TS")
    cmp = compare_frames(port, reference, "same rows")
    assert cmp.index_equal_overlap and cmp.status == STATUS_OK
    shorter = reference.iloc[3:]
    cmp = compare_frames(port.iloc[:4], shorter, "disjoint halves")
    assert (
        cmp.rows_overlap == 1 and cmp.prefix_of_reference is False
    )  # only the 4th stamp is shared
    cmp = compare_frames(port.iloc[:4], reference, "prefix")
    assert (
        cmp.rows_overlap == 4
        and cmp.prefix_of_reference is True
        and cmp.overlap_status == STATUS_OK
    )


def test_frame_to_markdown_and_max_abs() -> None:
    df = pd.DataFrame({"s": ["a", "b"], "f": [1.0, np.nan], "n": [3, 4]})
    text = frame_to_markdown(df)
    assert text.splitlines()[0] == "| s | f | n |"
    assert "| a | 1.0000 | 3 |" in text and "nan" in text
    assert max_abs(np.array([1.0, 2.0]), np.array([1.0, 2.5])) == 0.5
    assert np.isnan(max_abs(np.array([1.0]), np.array([1.0, 2.0])))
