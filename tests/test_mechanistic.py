"""Mechanistic dP core: tube diameter shrinks with deposited mass, dP in psi."""

from __future__ import annotations

import numpy as np
import pytest

from hxfouling import mechanistic as mx
from hxfouling.mechanistic import hx_pressure


def test_diameter_starts_at_design_value_minus_first_step_and_shrinks_monotonically() -> None:
    flow = np.full(50, 60.0)  # t/h through the exchanger
    k = (2.0e-6, 1000.0)  # (fouling coefficient yf, density rho)
    dp, d = hx_pressure(flow, k)
    step = (k[0] * (flow[0] / mx.N_TUBES) * mx.TIME_STEP_H) / (
        np.pi * k[1] * mx.TUBE_LENGTH_M * mx.TUBE_DIAMETER_M
    )
    assert d[0] == pytest.approx(mx.TUBE_DIAMETER_M - step)
    assert np.all(np.diff(d) < 0)
    assert np.all(np.diff(d) == pytest.approx(-step))
    assert d.shape == flow.shape == dp.shape


def test_zero_fouling_keeps_diameter_and_dp_constant_at_constant_flow() -> None:
    flow = np.full(20, 40.0)
    dp, d = hx_pressure(flow, (0.0, 1000.0))
    np.testing.assert_allclose(d, mx.TUBE_DIAMETER_M)
    np.testing.assert_allclose(dp, dp[0])


def test_dp_is_monotone_increasing_for_positive_fouling() -> None:
    flow = np.full(30, 55.0)  # constant flow: fouling is the only driver
    dp, _ = hx_pressure(flow, (1.0e-5, 1000.0))
    assert np.all(dp > 0)
    assert np.all(np.diff(dp) > 0)
    # random flows: fouling never lowers dP relative to the clean exchanger at the same flow
    rng = np.random.default_rng(0)
    random_flow = rng.uniform(40.0, 70.0, size=30)
    assert np.all(
        hx_pressure(random_flow, (1.0e-5, 1000.0))[0] >= hx_pressure(random_flow, (0.0, 1000.0))[0]
    )


def test_dp_matches_hand_computed_blasius_value() -> None:
    flow = np.array([54.0])  # t/h total
    yf, rho = 0.0, 1000.0
    dp, d = hx_pressure(flow, (yf, rho))
    m = flow[0] / mx.N_TUBES
    area = (np.pi / 4) * d[0] ** 2
    u = m / (rho * area)
    re = (rho * u * d[0]) / mx.VISCOSITY_PA_S
    f = 4 * 0.079 * re ** (-0.25)
    dp_pa = f * (mx.TUBE_LENGTH_M / d[0]) * rho * (u**2 / 2)
    assert dp[0] == pytest.approx(dp_pa / mx.PSI_PER_PA)
    assert dp[0] == pytest.approx(dp_pa / 6894.757)


def test_accepts_lists_and_returns_float64_arrays() -> None:
    dp, d = hx_pressure([50.0, 50.0, 50.0], [1e-6, 1000.0])
    assert isinstance(dp, np.ndarray) and dp.dtype == np.float64
    assert isinstance(d, np.ndarray) and d.dtype == np.float64


def test_constants_match_the_research_code() -> None:
    assert mx.TUBE_DIAMETER_M == 0.01905
    assert mx.N_TUBES == 900
    assert mx.TUBE_LENGTH_M == 6.0
    assert mx.VISCOSITY_PA_S == 1e-3
    assert pytest.approx(1 / 6) == mx.TIME_STEP_H
