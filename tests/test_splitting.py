"""Campaign split: same seed, same ``resample`` call, same test campaigns as the original."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.utils import resample

from hxfouling.splitting import split_campaigns
from tests.conftest import FeatureBuilder


def test_split_is_reproducible_and_matches_the_original_resample_call(
    feature_frame: FeatureBuilder,
) -> None:
    feats = feature_frame(n_campaigns=10, n_batches=6)
    train, test, test_ids = split_campaigns(feats, test_frac=0.3, seed=42)
    ids = feats["CAMPAIGN ID"].unique()
    expected = resample(ids, replace=False, n_samples=round(float(max(ids)) * 0.3), random_state=42)
    np.testing.assert_array_equal(test_ids, expected)
    assert len(test_ids) == round(float(max(ids)) * 0.3)
    # disjoint and complete
    assert set(train["CAMPAIGN ID"]).isdisjoint(set(test["CAMPAIGN ID"]))
    assert len(train) + len(test) == len(feats)
    assert set(test["CAMPAIGN ID"]) == set(test_ids)
    # deterministic across calls
    train2, test2, ids2 = split_campaigns(feats, test_frac=0.3, seed=42)
    pd.testing.assert_frame_equal(train, train2)
    pd.testing.assert_frame_equal(test, test2)
    np.testing.assert_array_equal(test_ids, ids2)


def test_split_defaults_are_test_frac_0_3_seed_42(feature_frame: FeatureBuilder) -> None:
    feats = feature_frame(n_campaigns=8, n_batches=5)
    train, test, ids = split_campaigns(feats)
    assert len(ids) == round(8 * 0.3)  # round(2.4) == 2
    assert set(test["CAMPAIGN ID"]) == set(ids)
    assert set(train["CAMPAIGN ID"]).isdisjoint(set(ids))


def test_split_keeps_row_order_of_the_parent_frame(feature_frame: FeatureBuilder) -> None:
    feats = feature_frame(n_campaigns=6, n_batches=5)
    train, test, _ = split_campaigns(feats, seed=1)
    assert list(train.index) == [
        i for i in feats.index if feats.loc[i, "CAMPAIGN ID"] in set(train["CAMPAIGN ID"])
    ]
    assert list(test.index) == [
        i for i in feats.index if feats.loc[i, "CAMPAIGN ID"] in set(test["CAMPAIGN ID"])
    ]


def test_split_uses_max_campaign_id_not_number_of_campaigns(feature_frame: FeatureBuilder) -> None:
    # campaigns numbered 1..10 but one removed: max id still drives n_test
    feats = feature_frame(n_campaigns=10, n_batches=4)
    feats = feats[feats["CAMPAIGN ID"] != 5.0]
    train, test, ids = split_campaigns(feats, test_frac=0.3, seed=42)
    assert len(ids) == round(10 * 0.3)
    assert 5.0 not in set(ids)
    assert 5.0 not in set(train["CAMPAIGN ID"]) and 5.0 not in set(test["CAMPAIGN ID"])
