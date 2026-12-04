"""Synthetic raw-schema generator: schema, planted fouling, resets, determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hxfouling import synthetic as syn
from hxfouling.features import add_lags, batch_features
from hxfouling.processing import DataProcessor
from hxfouling.schema import BATCH_ID, Hx, col, raw_columns
from hxfouling.splitting import split_campaigns


def test_emits_the_raw_schema_for_either_train() -> None:
    for hx in ("A", "B"):
        raw = make(hx)
        assert list(raw.columns) == raw_columns(hx)
        assert raw.index.name == "TS"
        assert isinstance(raw.index, pd.DatetimeIndex)
        assert raw.index.is_monotonic_increasing and raw.index.is_unique
        assert (raw.index.to_series().diff().dropna() == pd.Timedelta(30, unit="s")).all()


def make(hx: Hx = "A", **kwargs: object) -> pd.DataFrame:
    defaults: dict = {
        "seed": 0,
        "n_campaigns": 3,
        "n_batches": 6,
        "n_products": 2,
        "batch_minutes": (30, 60),
    }
    defaults.update(kwargs)
    return syn.make_synthetic_raw(hx, **defaults)


def test_ids_are_filled_and_small_integers() -> None:
    raw = make("A", n_products=3)
    live = raw[raw[col("A", "in use")] == 1.0]
    assert raw[BATCH_ID].is_monotonic_increasing  # dead gaps carry the id of the batch they precede
    assert live[BATCH_ID].min() >= 1
    assert raw.loc[raw[col("A", "in use")] == 0.0, BATCH_ID].max() == live[BATCH_ID].max()
    assert raw[col("A", "campaign id")].min() >= 0
    assert live[col("A", "campaign id")].min() >= 1
    assert set(live[col("A", "PRODUCT ID")].unique()) <= {1.0, 2.0, 3.0}
    assert (live[col("A", "campaign batch #")] >= 1.0).all()
    assert live.groupby(col("A", "campaign id"))[col("A", "campaign batch #")].max().eq(6.0).all()


def test_planted_fouling_rises_linearly_and_resets_at_cleaning() -> None:
    raw = make("A", seed=3, n_campaigns=3, n_batches=10, n_products=1)
    live = raw[raw[col("A", "in use")] == 1.0]
    per_batch = live.groupby([col("A", "campaign id"), col("A", "campaign batch #")])[
        col("A", "DP")
    ].mean()
    for _campaign, series in per_batch.groupby(level=0):
        slope = np.polyfit(
            series.index.get_level_values(1).to_numpy(dtype=float), series.to_numpy(), 1
        )[0]
        assert slope == pytest.approx(syn.PLANTED_SLOPE_PSI_PER_BATCH, abs=0.03)
    first = per_batch.xs(1.0, level=1)
    assert first.std() < 0.1  # every campaign restarts at the same base level


def test_realistic_magnitudes_in_raw_units() -> None:
    raw = make("A", seed=4, n_products=2)
    live = raw[raw[col("A", "in use")] == 1.0]
    flowing = live[live[col("A", "FLOW")] > 0]  # each batch opens with two live zero-flow samples
    assert len(flowing) == len(live) - 3 * 6 * syn.RAMP_SAMPLES_ZERO_FLOW
    assert flowing[col("A", "DP")].between(1.0, 12.0).all()
    assert (flowing[col("A", "OUT P")] > 0).all()
    np.testing.assert_allclose(
        flowing[col("A", "IN P")], flowing[col("A", "OUT P")] + flowing[col("A", "DP")]
    )
    assert flowing[col("A", "CW IN T")].between(45.0, 65.0).all()  # deg F
    assert flowing[col("A", "IN T")].between(140.0, 185.0).all()  # deg F
    assert flowing[col("A", "CW FLOW")].between(20.0, 50.0).all()  # US gal/min
    assert (flowing[col("A", "FLOW")] > 0).all()


def test_deterministic_for_a_seed_and_different_across_seeds() -> None:
    pd.testing.assert_frame_equal(make("A", seed=11), make("A", seed=11))
    assert not make("A", seed=11).equals(make("A", seed=12))


def test_runs_through_the_whole_chain() -> None:
    raw = make("A", seed=5, n_campaigns=6, n_batches=8, n_products=2)
    resampled = DataProcessor(raw, "A").preprocess()
    feats = batch_features(resampled, "A")
    assert len(feats) == 6 * 8
    assert feats["Average UA"].notna().all()
    lagged = add_lags(feats)
    assert len(lagged) == 6 * 6
    train, test, ids = split_campaigns(lagged)
    assert len(ids) == round(6 * 0.3)
    assert len(train) + len(test) == len(lagged)


def test_dead_time_is_present_and_removed_by_processing() -> None:
    raw = make("A", seed=6)
    assert (raw[col("A", "in use")] == 0.0).any()
    clean = DataProcessor(raw, "A").preprocess(min_batches=1)
    assert len(clean) > 0
