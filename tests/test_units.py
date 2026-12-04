"""Unit conversions: constants, sources, and bit-exact operation order."""

from __future__ import annotations

import numpy as np
import pytest

from hxfouling import units


def test_f_to_c_reference_points() -> None:
    assert units.f_to_c(32.0) == 0.0
    assert units.f_to_c(212.0) == 100.0
    assert units.f_to_c(-40.0) == -40.0
    assert units.f_to_c(np.array([98.6]))[0] == pytest.approx(37.0)


def test_gpm_to_ton_h_one_cubic_metre_per_minute_is_60_ton_per_hour() -> None:
    # 1 m3/min = 60 m3/h; with the water-density assumption (1 t/m3) that is 60 t/h.
    assert units.gpm_to_ton_h(units.US_GALLONS_PER_M3) == 60.0
    assert units.gpm_to_ton_h(1.0) == pytest.approx(0.227125, rel=1e-5)


def test_lbmin_to_ton_h_one_kilogram_per_minute_is_0_06_ton_per_hour() -> None:
    assert units.lbmin_to_ton_h(units.POUNDS_PER_KG) == 0.06
    assert units.lbmin_to_ton_h(2.205 * 1000) == pytest.approx(60.0)


def test_conversions_are_vectorised_and_keep_dtype() -> None:
    x = np.linspace(0.0, 100.0, 11)
    assert units.f_to_c(x).shape == x.shape
    assert units.gpm_to_ton_h(x).dtype == np.float64


@pytest.mark.parametrize(
    ("fn", "reference"),
    [
        (units.gpm_to_ton_h, lambda x: (x / 264.172) * 60 * 1000 / 1000),
        (units.lbmin_to_ton_h, lambda x: (x / 2.205) * 60 / 1000),
        (units.f_to_c, lambda x: (x - 32) * (5 / 9)),
    ],
)
def test_bit_identical_to_original_operation_order(fn, reference) -> None:  # type: ignore[no-untyped-def]
    """The research code's left-to-right arithmetic must be reproduced bit for bit.

    The gal/min -> t/h chain in particular carries a ``* 1000 / 1000`` (kg/m3 -> t/m3)
    that does NOT cancel exactly in floating point, so simplifying it would break the
    byte-level regression against the original artefacts.
    """
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 300.0, size=100_000)
    np.testing.assert_array_equal(fn(x), reference(x))


def test_constants_document_their_sources() -> None:
    assert pytest.approx(1000 / 3.785411784, rel=1e-4) == units.US_GALLONS_PER_M3
    assert pytest.approx(2.2046226218, rel=1e-3) == units.POUNDS_PER_KG
    assert units.WATER_DENSITY_KG_PER_M3 == 1000.0
    assert units.CP_WATER_KJ_PER_T_K == 4181.0  # J/(kg K) == kJ/(t K)
    assert pytest.approx(6894.757, rel=1e-6) == units.PSI_PER_PA
    assert "density" in units.gpm_to_ton_h.__doc__
