"""Regression tests for shared feature engineering utilities."""

import numpy as np
import pytest

from pantheon.features.utils import (
    parse_lap_time,
    robust_scale,
)


# ==========================================================
# Lap-time parsing
# ==========================================================


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1:23.456", 83.456),
        ("0:59.999", 59.999),
        ("2:00.000", 120.0),
        ("83.456", 83.456),
        (" 1:23.456 ", 83.456),
        ("0", 0.0),
        ("", np.nan),
        (" ", np.nan),
        (r"\N", np.nan),
        (None, np.nan),
        (np.nan, np.nan),
        (83.456, np.nan),
        ("invalid", np.nan),
        ("1:invalid", np.nan),
        ("1:2:3", 1.0),
    ],
)
def test_parse_lap_time(value, expected):

    actual = parse_lap_time(value)

    np.testing.assert_equal(actual, expected)


# ==========================================================
# Robust scale
# ==========================================================


@pytest.mark.parametrize(
    "values,expected",
    [
        ([1, 2, 3, 4, 5], 1.4826),
        ([5, 5, 5, 5], 1e-8),
        ([1], 1e-8),
        ([1, 2], 0.7413),
        ([1, 2, 3, 4, 1000], 1.4826),
        ([1, 1, 1, 1, 10], 3.6),
        ([1, 1 + 1e-12, 1 + 2e-12], 1e-8),
        ([-5, -3, -1, 0, 1], 2.9652),
        ([1, 2, np.nan], np.nan),
        ([np.nan, np.nan], np.nan),
    ],
)
def test_robust_scale(values, expected):

    actual = robust_scale(values)

    np.testing.assert_equal(actual, expected)


def test_robust_scale_translation_invariance():

    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    np.testing.assert_equal(
        robust_scale(values + 100.0),
        robust_scale(values),
    )


def test_robust_scale_scaling():

    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    np.testing.assert_allclose(
        robust_scale(values * 10.0),
        robust_scale(values) * 10.0,
        rtol=1e-14,
        atol=0.0,
    )


def test_robust_scale_order_invariance():

    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])

    shuffled = values[[4, 1, 3, 0, 2]]

    np.testing.assert_equal(
        robust_scale(shuffled),
        robust_scale(values),
    )


def test_robust_scale_population_std_fallback():

    values = np.array([1.0, 1.0, 1.0, 1.0, 10.0])

    np.testing.assert_equal(
        robust_scale(values),
        np.std(values, ddof=0),
    )


def test_robust_scale_preserves_input():

    values = np.array([5.0, 1.0, 3.0, 2.0, 4.0])

    before = values.copy()

    robust_scale(values)

    np.testing.assert_array_equal(
        values,
        before,
    )


def test_robust_scale_numpy_array_equivalence():

    values = [1.0, 2.0, 3.0, 4.0, 5.0]

    np.testing.assert_equal(
        robust_scale(values),
        robust_scale(np.asarray(values)),
    )