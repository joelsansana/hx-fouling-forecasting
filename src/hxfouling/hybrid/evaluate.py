"""Split and repeated cross-validation of the hybrid strategies.

The research scripts repeated their random 20 % campaign split 30 times and
collected one RMSE per output and repeat (``Parallel(n_jobs=cpu_count)`` over an
unseeded loop).  Here the split comes from the shared draw
(:func:`hxfouling.splitting.draw_test_campaigns`, applied to the resampled
frame's campaign ids and then to both frames), every repeat ``k`` is seeded
(``seed + k`` for the split, ``random_state + k`` for the MLP), and the
parallelism is a plain ``n_jobs`` (joblib, sequential when ``1``).
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from pandas import DataFrame

from hxfouling.hybrid.base import HybridStrategy
from hxfouling.hybrid.competitive import Competitive
from hxfouling.hybrid.cooperative import CooperativeHigh, CooperativeHigh2, CooperativeLow
from hxfouling.hybrid.serial import Serial
from hxfouling.pipeline import FeatureFrames
from hxfouling.schema import CAMPAIGN_ID, Hx, col
from hxfouling.splitting import draw_test_campaigns

DEFAULT_TEST_FRAC: Final = 0.2  # the hybrid scripts' 20 %
DEFAULT_REPEATS: Final = 30  # the hybrid scripts' 30 random splits

HYBRID_VARIANTS: Final[dict[str, type[HybridStrategy]]] = {
    "competitive": Competitive,
    "cooperative_high": CooperativeHigh,
    "cooperative_high2": CooperativeHigh2,
    "cooperative_low": CooperativeLow,
    "serial": Serial,
}


def build_hybrid(name: str, hx: Hx, *, random_state: int = 0, n_jobs: int = 1) -> HybridStrategy:
    """Instantiate a strategy by variant name (``HYBRID_VARIANTS``)."""
    try:
        cls = HYBRID_VARIANTS[name]
    except KeyError as exc:
        msg = f"unknown hybrid {name!r}; HYBRID_VARIANTS has {sorted(HYBRID_VARIANTS)}"
        raise KeyError(msg) from exc
    return cls(hx, random_state=random_state, n_jobs=n_jobs)


def split_hybrid(
    frames: FeatureFrames, test_frac: float = DEFAULT_TEST_FRAC, seed: int = 0
) -> tuple[FeatureFrames, FeatureFrames, NDArray[np.float64]]:
    """Split a :class:`FeatureFrames` into training and test campaigns with the shared draw.

    The ids are drawn from the **resampled** frame's campaigns (as the scripts
    do) and applied to both the resampled and the lagged feature frame.
    Returns ``(train, test, test_ids)``.
    """
    campaign_col = col(frames.hx, "campaign id")
    test_ids = draw_test_campaigns(frames.resampled[campaign_col].unique(), test_frac, seed)
    in_test_resampled = frames.resampled[campaign_col].isin(test_ids).to_numpy()
    in_test_lagged = frames.lagged[CAMPAIGN_ID].isin(test_ids).to_numpy()
    train = FeatureFrames(
        hx=frames.hx,
        resampled=frames.resampled.loc[~in_test_resampled],
        features=frames.features.loc[~frames.features[CAMPAIGN_ID].isin(test_ids)],
        lagged=frames.lagged.loc[~in_test_lagged],
    )
    test = FeatureFrames(
        hx=frames.hx,
        resampled=frames.resampled.loc[in_test_resampled],
        features=frames.features.loc[frames.features[CAMPAIGN_ID].isin(test_ids)],
        lagged=frames.lagged.loc[in_test_lagged],
    )
    return train, test, test_ids


def _score_repeat(
    variant: str,
    frames: FeatureFrames,
    test_frac: float,
    seed: int,
    random_state: int,
    repeat: int,
    n_jobs: int,
) -> dict[str, float]:
    train, test, _ = split_hybrid(frames, test_frac, seed + repeat)
    strategy = build_hybrid(variant, frames.hx, random_state=random_state + repeat, n_jobs=n_jobs)
    return strategy.fit(train).predict(test).rmse_by_output()


def repeated_cv(
    variant: str,
    frames: FeatureFrames,
    *,
    repeats: int = DEFAULT_REPEATS,
    test_frac: float = DEFAULT_TEST_FRAC,
    seed: int = 0,
    random_state: int = 0,
    n_jobs: int = 1,
) -> DataFrame:
    """RMSE of every output over ``repeats`` seeded random splits (one row per repeat)."""
    if variant not in HYBRID_VARIANTS:
        msg = f"unknown hybrid {variant!r}; HYBRID_VARIANTS has {sorted(HYBRID_VARIANTS)}"
        raise KeyError(msg)
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_score_repeat)(variant, frames, test_frac, seed, random_state, k, n_jobs)
        for k in range(repeats)
    )
    return pd.DataFrame(list(rows), columns=list(HYBRID_VARIANTS[variant].outputs))


__all__ = [
    "DEFAULT_REPEATS",
    "DEFAULT_TEST_FRAC",
    "HYBRID_VARIANTS",
    "build_hybrid",
    "repeated_cv",
    "split_hybrid",
]
