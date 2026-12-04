"""Processing chain: datetime index, metric conversion, dead-time removal, batch time, resampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hxfouling.processing import DataProcessor
from hxfouling.schema import (
    ACTIVE_TSC,
    BATCH_ID,
    BATCH_TIME,
    Hx,
    clean_columns,
    col,
    raw_columns,
)
from hxfouling.synthetic import make_synthetic_raw
from hxfouling.units import f_to_c, gpm_to_ton_h, lbmin_to_ton_h


def _raw(hx: Hx = "A") -> pd.DataFrame:
    """A tiny raw frame in US units with dead time and zero-flow samples."""
    ts = pd.date_range("2019-01-01", periods=12, freq="30s")
    rows = []
    for i in range(len(ts)):
        live = i >= 2
        ramp = i == 2  # live but flow still zero: dropped by the FLOW > 0 filter
        rows.append(
            {
                BATCH_ID: 1,
                col(hx, "CW OUT T"): 77.0 if live else 0.0,
                col(hx, "CW IN T"): 59.0 if live else 0.0,
                col(hx, "CW FLOW"): 36.0 if live else 0.0,
                col(hx, "OUT T"): 104.0 if live else 0.0,
                col(hx, "IN P"): 9.0 if live else 0.0,
                col(hx, "OUT P"): 4.0 if live else 0.0,
                col(hx, "DP"): 5.0 if live else 0.0,
                col(hx, "PRODUCT ID"): 7.0 if live else 0.0,
                col(hx, "IN T"): 158.0 if live else 0.0,
                col(hx, "FLOW"): 2215.0 if (live and not ramp) else 0.0,
                col(hx, "campaign id"): 1,
                col(hx, "in use"): 1.0 if live else 0.0,
                col(hx, "campaign batch #"): 1.0,
            }
        )
    return pd.DataFrame(rows, index=pd.DatetimeIndex(ts, name="TS"))


def test_raw_columns_match_the_research_layout() -> None:
    assert raw_columns("A")[0] == BATCH_ID
    assert raw_columns("A")[1] == "HX-A_CW OUT T"
    assert raw_columns("B")[-1] == "HX-B_campaign batch #"
    assert len(raw_columns("A")) == 14
    expected_clean = [
        BATCH_ID,
        *[
            f"HX-A_{n}"
            for n in (
                "CW OUT T",
                "CW IN T",
                "CW FLOW",
                "OUT T",
                "IN P",
                "OUT P",
                "DP",
                "PRODUCT ID",
                "IN T",
                "FLOW",
                "campaign id",
                "campaign batch #",
            )
        ],
        "HX-A_DT CW",
        "HX-A_DT HX",
        ACTIVE_TSC,
        BATCH_TIME,
    ]
    assert clean_columns("A") == expected_clean


def test_to_datetime_and_metric_conversion() -> None:
    proc = DataProcessor(_raw(), "A").to_datetime().to_metric()
    assert isinstance(proc.df.index, pd.DatetimeIndex)
    assert proc.df.index.name == "TS"
    # 36 US gal/min -> 8.170 t/h ; 2215 lb/min -> 60.27 t/h ; 77 F -> 25 C
    np.testing.assert_allclose(
        proc.df.loc[proc.df.index[5], col("A", "CW FLOW")], gpm_to_ton_h(36.0)
    )
    np.testing.assert_allclose(
        proc.df.loc[proc.df.index[5], col("A", "FLOW")], lbmin_to_ton_h(2215.0)
    )
    assert proc.df.loc[proc.df.index[5], col("A", "CW OUT T")] == pytest.approx(25.0)
    assert proc.df.loc[proc.df.index[5], col("A", "DT CW")] == pytest.approx(
        f_to_c(77.0) - f_to_c(59.0)
    )
    assert proc.df.loc[proc.df.index[5], col("A", "DT HX")] == pytest.approx(
        f_to_c(104.0) - f_to_c(158.0)
    )
    assert proc.df.columns[-2:].tolist() == [col("A", "DT CW"), col("A", "DT HX")]


def test_drop_dead_time_filters_in_use_then_positive_flow_and_pressures() -> None:
    proc = DataProcessor(_raw(), "A").to_datetime().to_metric().drop_dead_time()
    assert col("A", "in use") not in proc.df.columns
    assert len(proc.df) == 9  # 12 rows - 2 idle (in use 0) - 1 live zero-flow ramp row
    assert (proc.df[col("A", "FLOW")] > 0).all()
    # a live row with non-positive pressure is dropped as well
    raw = _raw()
    raw.loc[raw.index[5], col("A", "IN P")] = 0.0
    proc2 = DataProcessor(raw, "A").to_datetime().to_metric().drop_dead_time()
    assert raw.index[5] not in proc2.df.index
    assert list(proc2.df.columns) == list(proc.df.columns)


def test_batch_time_counts_samples_within_campaign_and_batch() -> None:
    proc = DataProcessor(_raw(), "A").to_datetime().to_metric().drop_dead_time().batch_time()
    # nine surviving samples at 30 s: 0, 0.5, 1.0, ... minutes
    np.testing.assert_array_equal(proc.df[ACTIVE_TSC].to_numpy(), np.arange(9) * 30 / 60)
    np.testing.assert_array_equal(proc.df[BATCH_TIME].to_numpy(), np.arange(9) * 30 / 60)
    assert list(proc.df.columns) == clean_columns("A")
    assert proc.df.index.name == "TS"


def test_batch_time_restarts_per_campaign() -> None:
    raw = pd.concat([_raw(), _raw()])
    raw.index = pd.date_range("2019-01-01", periods=len(raw), freq="30s")
    second = raw.index[len(raw) // 2 :]
    raw.loc[second, col("A", "campaign id")] = 2
    raw.loc[second, BATCH_ID] = 2
    proc = DataProcessor(raw, "A").to_datetime().to_metric().drop_dead_time().batch_time()
    tsc = proc.df[ACTIVE_TSC]
    assert tsc[proc.df[col("A", "campaign id")] == 2].max() == pytest.approx(
        tsc[proc.df[col("A", "campaign id")] == 1].max()
    )


def test_preprocess_resamples_per_batch_and_returns_resampled_frame() -> None:
    raw = _raw()
    proc = DataProcessor(raw, "A")
    resampled = proc.preprocess(resample="10min", min_batches=1)
    assert isinstance(resampled, pd.DataFrame)
    assert list(resampled.columns) == clean_columns("A")
    assert len(resampled) == 1  # nine samples inside one 10-minute bin of the same batch
    assert resampled.index[0] == pd.Timestamp("2019-01-01 00:00:00")
    assert resampled[col("A", "DP")].iloc[0] == pytest.approx(5.0)
    # the clean frame is kept alongside the resampled one
    assert len(proc.clean_) == 9
    assert proc.clean_.index.equals(proc.df.index) is False or len(proc.df) == 1
    # the input frame is not mutated
    assert col("A", "in use") in raw.columns and raw.index.name == "TS"


def test_preprocess_drops_campaigns_with_fewer_than_min_batches() -> None:
    raw = make_synthetic_raw(
        "A", seed=1, n_campaigns=2, n_batches=3, n_products=1, batch_minutes=(30, 30)
    )
    kept = DataProcessor(raw, "A").preprocess(min_batches=1)
    dropped = DataProcessor(raw, "A").preprocess(min_batches=5)
    assert kept[col("A", "campaign id")].nunique() == 2
    assert len(dropped) == 0
    mixed = make_synthetic_raw(
        "A", seed=1, n_campaigns=3, n_batches=6, n_products=1, batch_minutes=(30, 30)
    )
    short = mixed[col("A", "campaign id")] == 2
    mixed = mixed[~(short & (mixed[col("A", "campaign batch #")] > 3))]
    out = DataProcessor(mixed, "A").preprocess(min_batches=5)
    assert set(out[col("A", "campaign id")].unique()) == {1.0, 3.0}


def test_resample_rule_is_parameterised() -> None:
    raw = make_synthetic_raw(
        "A", seed=2, n_campaigns=1, n_batches=4, n_products=1, batch_minutes=(60, 60)
    )
    ten = DataProcessor(raw, "A").preprocess(resample="10min", min_batches=1)
    five = DataProcessor(raw, "A").preprocess(resample="5min", min_batches=1)
    assert len(five) > len(ten)
    assert ten[col("A", "campaign id")].nunique() == 1


def test_rejects_unknown_train() -> None:
    with pytest.raises(ValueError, match="hx"):
        DataProcessor(_raw(), "C")  # type: ignore[arg-type]
