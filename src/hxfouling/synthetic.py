"""Synthetic raw-schema generator (public stand-in for the proprietary exports).

The generator emits a frame with the exact raw column layout of a train
(``TS`` index at ``freq`` cadence, ``batch id`` + the 13 ``HX-<x>_`` columns, US
units) so that every stage of the real pipeline can be exercised without the
plant data.

Planted signal
--------------
The pressure drop of batch ``b`` (1-based within its campaign) is

    DP = DP_BASE_PSI + PLANTED_SLOPE_PSI_PER_BATCH * (b - 1) + offset[product] + noise

with ``PLANTED_SLOPE_PSI_PER_BATCH = 0.12`` psi per batch: a linear fouling
trend that **resets to the base level at every cleaning** (new campaign).  Each
product has its own flow, inlet/outlet temperature and dP offset so that the
one-hot block and the covariates carry information.  Dead time (``in use = 0``)
precedes every campaign and separates batches, and each batch opens with two
live-but-zero-flow samples; both are removed by ``drop_dead_time``.

Product ids are small integers ``1..n_products``; campaign ids ``1..n_campaigns``;
batch ids are a global counter starting at 1 (the leading dead block is batch 0
and every dead gap carries the id of the batch it precedes, like the real
exports).  Everything is drawn from a ``numpy.random.default_rng(seed)``.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from hxfouling.schema import BATCH_ID, Hx, col, raw_columns, validate_hx
from hxfouling.units import POUNDS_PER_KG, US_GALLONS_PER_M3

PLANTED_SLOPE_PSI_PER_BATCH: Final = 0.12
DP_BASE_PSI: Final = 3.6
DP_SAMPLE_NOISE_PSI: Final = 0.05
PRODUCT_DP_OFFSET_RANGE: Final = (-0.25, 0.25)
PROCESS_FLOW_TON_H_RANGE: Final = (45.0, 65.0)
PROCESS_FLOW_NOISE_TON_H: Final = 1.5
INLET_TEMP_C_RANGE: Final = (68.0, 76.0)
OUTLET_TEMP_C_RANGE: Final = (38.0, 44.0)
TEMP_NOISE_C: Final = 0.4
CW_FLOW_TON_H_MEAN: Final = 8.0
CW_FLOW_NOISE_TON_H: Final = 0.4
CW_INLET_TEMP_C: Final = 15.0
CW_INLET_NOISE_C: Final = 0.8
DT_CW_RANGE_C: Final = (8.0, 13.0)
OUTLET_PRESSURE_PSI: Final = 4.0
OUTLET_PRESSURE_NOISE_PSI: Final = 0.3
DEAD_SAMPLES_BEFORE_CAMPAIGN: Final = 5
DEAD_SAMPLES_BETWEEN_BATCHES: Final = 3
RAMP_SAMPLES_ZERO_FLOW: Final = 2
DEFAULT_FREQ: Final = "30s"
DEFAULT_BATCH_MINUTES: Final = (60, 180)
START: Final = "2019-01-01 00:00:00"


def _ton_h_to_gpm(ton_h: float) -> float:
    return ton_h * US_GALLONS_PER_M3 / 60.0


def _ton_h_to_lb_min(ton_h: float) -> float:
    return ton_h * 1000.0 / 60.0 * POUNDS_PER_KG


def _c_to_f(celsius: float) -> float:
    return celsius * 9.0 / 5.0 + 32.0


def make_synthetic_raw(
    hx: Hx,
    seed: int = 0,
    n_campaigns: int = 8,
    n_batches: int = 20,
    n_products: int = 4,
    freq: str = DEFAULT_FREQ,
    batch_minutes: tuple[int, int] = DEFAULT_BATCH_MINUTES,
) -> pd.DataFrame:
    """Return a raw-schema frame for train ``hx`` with a planted linear fouling trend.

    ``batch_minutes`` is the inclusive range of batch durations; every batch is a
    whole number of ``freq`` samples.  See the module docstring for the signal.
    """
    label = validate_hx(hx)
    if min(n_campaigns, n_batches, n_products) < 1:
        msg = "n_campaigns, n_batches and n_products must all be >= 1"
        raise ValueError(msg)
    # ``to_offset`` + integer construction avoid pandas 2.3's generic-unit Timedelta path
    # (a DeprecationWarning under NumPy >= 2.5 that the suite escalates to an error).
    offset = pd.tseries.frequencies.to_offset(freq)
    step_seconds = offset.nanos / 1_000_000_000
    if step_seconds <= 0 or 60 % step_seconds:
        msg = f"freq must be a positive number of seconds dividing one minute, got {freq!r}"
        raise ValueError(msg)
    step = pd.Timedelta(int(offset.nanos), unit="ns")
    samples_per_minute = int(60 / step_seconds)
    rng = np.random.default_rng(seed)

    flow_mean = rng.uniform(*PROCESS_FLOW_TON_H_RANGE, size=n_products)
    tin_mean = rng.uniform(*INLET_TEMP_C_RANGE, size=n_products)
    tout_mean = rng.uniform(*OUTLET_TEMP_C_RANGE, size=n_products)
    dp_offset = rng.uniform(*PRODUCT_DP_OFFSET_RANGE, size=n_products)

    rows: list[list[float]] = []
    stamps: list[pd.Timestamp] = []
    batch_ids: list[int] = []
    clock = pd.Timestamp(START)

    def emit(n: int, batch: int, campaign: int, cbatch: int, product: int, dp_level: float) -> None:
        """Emit ``n`` samples of batch ``batch``; ``dp_level`` < 0 marks dead time."""
        nonlocal clock
        live = dp_level >= 0.0
        for s in range(n):
            if not live:
                rows.append([0.0] * 10 + [float(campaign), 0.0, float(cbatch)])
                stamps.append(clock)
                batch_ids.append(batch)
                clock += step
                continue
            ramp = s < RAMP_SAMPLES_ZERO_FLOW
            p = product - 1
            process_flow = (
                0.0 if ramp else float(flow_mean[p] + rng.normal(0, PROCESS_FLOW_NOISE_TON_H))
            )
            cw_flow = float(CW_FLOW_TON_H_MEAN + rng.normal(0, CW_FLOW_NOISE_TON_H))
            cw_in = float(CW_INLET_TEMP_C + rng.normal(0, CW_INLET_NOISE_C))
            cw_out = cw_in + float(rng.uniform(*DT_CW_RANGE_C))
            tin = float(tin_mean[p] + rng.normal(0, TEMP_NOISE_C))
            tout = float(tout_mean[p] + rng.normal(0, TEMP_NOISE_C))
            dp = float(dp_level + rng.normal(0, DP_SAMPLE_NOISE_PSI))
            out_p = float(OUTLET_PRESSURE_PSI + rng.normal(0, OUTLET_PRESSURE_NOISE_PSI))
            rows.append(
                [
                    _c_to_f(cw_out),
                    _c_to_f(cw_in),
                    _ton_h_to_gpm(cw_flow),
                    _c_to_f(tout),
                    out_p + dp,
                    out_p,
                    dp,
                    float(product),
                    _c_to_f(tin),
                    _ton_h_to_lb_min(process_flow),
                    float(campaign),
                    1.0,
                    float(cbatch),
                ]
            )
            stamps.append(clock)
            batch_ids.append(batch)
            clock += step

    # leading dead block (batch 0 / campaign 0 / in use 0), like the real exports
    for _ in range(DEAD_SAMPLES_BEFORE_CAMPAIGN):
        rows.append([0.0] * 13)
        stamps.append(clock)
        batch_ids.append(0)
        clock += step

    batch = 0
    for campaign in range(1, n_campaigns + 1):
        emit(DEAD_SAMPLES_BETWEEN_BATCHES, batch + 1, campaign, 0, 0, -1.0)
        for b in range(1, n_batches + 1):
            batch += 1
            product = int(rng.integers(1, n_products + 1))
            minutes = int(rng.integers(batch_minutes[0], batch_minutes[1] + 1))
            dp_level = DP_BASE_PSI + PLANTED_SLOPE_PSI_PER_BATCH * (b - 1) + dp_offset[product - 1]
            emit(minutes * samples_per_minute, batch, campaign, b, product, dp_level)
            emit(DEAD_SAMPLES_BETWEEN_BATCHES, batch, campaign, b, product, -1.0)

    data = np.asarray(rows, dtype=float)
    frame = pd.DataFrame(
        data, columns=raw_columns(label)[1:], index=pd.DatetimeIndex(stamps, name="TS")
    )
    frame.insert(0, BATCH_ID, np.asarray(batch_ids, dtype=np.int64))
    frame[col(label, "campaign id")] = frame[col(label, "campaign id")].astype(np.int64)
    return frame
