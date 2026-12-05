"""Campaign-level train/test split.

The research code draws the test campaigns with ``sklearn.utils.resample``
(without replacement, seeded).  The number drawn is ``round(max(campaign id) *
test_frac)`` — the *largest id*, not the number of campaigns — and the split is
reproduced here with the same call so a given seed selects the same campaigns.
"""

from __future__ import annotations

import logging
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.utils import resample

from hxfouling.schema import CAMPAIGN_ID

_log: Final = logging.getLogger(__name__)


def draw_test_campaigns(ids: ArrayLike, test_frac: float, seed: int) -> NDArray[np.float64]:
    """The research draw: ``round(max(id) * test_frac)`` ids, without replacement, seeded.

    Shared by :func:`split_campaigns` (feature frame) and the hybrid split
    (resampled + feature frames), so every experiment draws its test campaigns
    the same way.
    """
    ids = np.asarray(ids)
    n_test = round(float(np.max(ids)) * test_frac)
    return np.asarray(
        resample(ids, replace=False, n_samples=n_test, random_state=seed),
        dtype=float,
    )


def split_campaigns(
    features: pd.DataFrame,
    test_frac: float = 0.3,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.float64]]:
    """Split a (lagged) feature frame into training and test campaigns.

    Returns ``(train, test, test_ids)`` where ``test_ids`` is the array drawn by
    ``resample`` (in its order).  Rows keep their parent order inside each frame.
    """
    if not 0.0 < test_frac < 1.0:
        msg = f"test_frac must be in (0, 1), got {test_frac}"
        raise ValueError(msg)
    test_ids = draw_test_campaigns(features[CAMPAIGN_ID].unique(), test_frac, seed)
    is_test = features[CAMPAIGN_ID].isin(test_ids)
    train = features.loc[~is_test]
    test = features.loc[is_test]
    _log.info(
        "split: %d train rows / %d test rows; %d test campaigns of %d (seed %d)",
        len(train),
        len(test),
        len(test_ids),
        features[CAMPAIGN_ID].nunique(),
        seed,
    )
    return train, test, test_ids
