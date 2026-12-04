"""Raw-export processing: datetime index, metric conversion, dead time, batch time, resampling.

The chain reproduces the research code step for step:

1. ``to_datetime`` — the ``TS`` index becomes a ``DatetimeIndex``.
2. ``to_metric`` — gal/min -> t/h (water density), lb/min -> t/h, degF -> degC,
   plus ``DT CW`` and ``DT HX``.
3. ``drop_dead_time`` — keep rows with ``in use == 1``, then positive process
   flow, then positive inlet and outlet pressures; the ``in use`` column goes.
4. ``batch_time`` — ``Active TSC`` (minutes since the campaign started) and
   ``batch time`` (minutes since the batch started), 30-second samples.
5. ``aggregate`` — per batch, a 10-minute mean; rows with any NaN go; campaigns
   with fewer than ``min_batches`` batches go.

Nothing is written here: :meth:`DataProcessor.preprocess` returns the resampled
frame and leaves the clean frame on ``clean_``; :mod:`hxfouling.io` writes files.
"""

from __future__ import annotations

import logging
from typing import Final

import pandas as pd
from pandas import DataFrame

from hxfouling.schema import (
    ACTIVE_TSC,
    BATCH_ID,
    BATCH_TIME,
    SAMPLE_SECONDS,
    SECONDS_PER_MINUTE,
    TIMESTAMP_INDEX,
    Hx,
    col,
    validate_hx,
)
from hxfouling.units import f_to_c, gpm_to_ton_h, lbmin_to_ton_h

_log: Final = logging.getLogger(__name__)


class DataProcessor:
    """Step-wise processor for one raw export of train ``hx`` (methods chain on ``self``)."""

    hx: Hx
    df: DataFrame
    clean_: DataFrame | None

    def __init__(self, df: DataFrame, hx: Hx) -> None:
        self.hx = validate_hx(hx)
        self.df = df.copy()
        self.clean_ = None

    def to_datetime(self) -> DataProcessor:
        """Parse the index into a ``DatetimeIndex`` (named ``TS`` in the raw exports)."""
        self.df.index = pd.to_datetime(self.df.index)
        if self.df.index.name is None:
            self.df.index.name = TIMESTAMP_INDEX
        return self

    def to_metric(self) -> DataProcessor:
        """Convert flows to t/h and temperatures to degC; add ``DT CW`` and ``DT HX``."""
        df = self.df
        df[col(self.hx, "CW FLOW")] = gpm_to_ton_h(df[col(self.hx, "CW FLOW")])
        df[col(self.hx, "FLOW")] = lbmin_to_ton_h(df[col(self.hx, "FLOW")])
        for name in ("CW IN T", "CW OUT T", "IN T", "OUT T"):
            df[col(self.hx, name)] = f_to_c(df[col(self.hx, name)])
        df[col(self.hx, "DT CW")] = df[col(self.hx, "CW OUT T")] - df[col(self.hx, "CW IN T")]
        df[col(self.hx, "DT HX")] = df[col(self.hx, "OUT T")] - df[col(self.hx, "IN T")]
        return self

    def drop_dead_time(self) -> DataProcessor:
        """Keep ``in use == 1`` rows with positive flow and positive inlet/outlet pressure."""
        df = self.df[self.df[col(self.hx, "in use")] == 1].drop(columns=[col(self.hx, "in use")])
        for name in ("FLOW", "IN P", "OUT P"):
            df = df[df[col(self.hx, name)] > 0]
        self.df = df.copy()  # explicit copy: no SettingWithCopyWarning on pandas 2.x
        _log.info("[%s] %d live rows after dead-time removal", self.hx, len(self.df))
        return self

    def batch_time(self) -> DataProcessor:
        """Minutes since campaign start (``Active TSC``) and since batch start (``batch time``)."""
        minutes_per_sample = SAMPLE_SECONDS / SECONDS_PER_MINUTE
        self.df[ACTIVE_TSC] = (
            self.df.groupby(col(self.hx, "campaign id"), sort=False).cumcount() * minutes_per_sample
        )
        self.df[BATCH_TIME] = self.df.groupby(BATCH_ID, sort=False).cumcount() * minutes_per_sample
        return self

    def aggregate(self, rule: str = "10min", min_batches: int = 5) -> DataFrame:
        """Per-batch ``rule`` means, NaN-free, campaigns with fewer than ``min_batches`` batches dropped."""
        parts = [grp.resample(rule).mean() for _, grp in self.df.groupby(BATCH_ID, sort=False)]
        out = pd.concat(parts).dropna()
        campaign = col(self.hx, "campaign id")
        n_batches = out.groupby(campaign)[BATCH_ID].nunique()
        keep = n_batches[n_batches >= min_batches].index
        dropped = sorted(set(n_batches.index) - set(keep))
        out = out[out[campaign].isin(keep)]
        _log.info(
            "[%s] resampled to %d rows; %d campaigns kept, %d dropped (< %d batches)",
            self.hx,
            len(out),
            len(keep),
            len(dropped),
            min_batches,
        )
        return out

    def clean_frame(self) -> DataFrame:
        """The clean frame produced by :meth:`preprocess` (before resampling)."""
        if self.clean_ is None:
            msg = "DataProcessor.preprocess() must run first"
            raise RuntimeError(msg)
        return self.clean_

    def preprocess(self, resample: str = "10min", min_batches: int = 5) -> DataFrame:
        """Run the whole chain; returns the resampled frame, keeps the clean frame on ``clean_``."""
        self.to_datetime().to_metric().drop_dead_time().batch_time()
        self.clean_ = self.df
        self.df = self.aggregate(resample, min_batches)
        return self.df
