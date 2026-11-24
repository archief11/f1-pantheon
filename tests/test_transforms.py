
"""Regression tests for shared data transformation helpers."""

import numpy as np
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

from pantheon.data.transforms import (
    finite_int,
    lap_time_to_ms,
    max_numeric_id,
    align_columns,
    append_unique,
)


# ------------------------------------------------------------------
# Integer conversion
# ------------------------------------------------------------------

@pytest.mark.parametrize(
    "value, expected",
    [
        (12, 12),
        (12.9, 12),
        ("12", 12),
        ("12.9", 12),
        ("-12.9", -12),
        ("0", 0),
        ("1e3", 1000),
        (None, None),
        ("", None),
        ("\\N", None),
        ("invalid", None),
        (np.nan, None),
    ],
)
def test_finite_int(value, expected):
    assert finite_int(value) == expected


def test_finite_int_custom_default():
    assert finite_int("invalid", default=-1) == -1


# ------------------------------------------------------------------
# Lap-time conversion
# ------------------------------------------------------------------

@pytest.mark.parametrize(
    "value, expected",
    [
        ("1:32.456", 92456),
        ("0:59.999", 59999),
        ("2:00.000", 120000),
        ("1:02:03.456", 3723456),
        (" 1:32.456 ", 92456),
        ("1:00.0006", 60001),
        ("0:00.000", 0),
    ],
)
def test_lap_time_to_ms(value, expected):
    assert lap_time_to_ms(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        " ",
        "\\N",
        "invalid",
        "92.456",
        "1:2:3:4",
        92456,
        np.nan,
    ],
)
def test_invalid_lap_time(value):
    assert np.isnan(lap_time_to_ms(value))


# ------------------------------------------------------------------
# Local identifier allocation
# ------------------------------------------------------------------

def test_max_numeric_id():
    df = pd.DataFrame(
        {"driverId": [1, 12, 5]}
    )

    assert max_numeric_id(df, "driverId") == 12


def test_max_numeric_id_numeric_strings():
    df = pd.DataFrame(
        {"driverId": ["1", "12", "5"]}
    )

    assert max_numeric_id(df, "driverId") == 12


def test_max_numeric_id_mixed_values():
    df = pd.DataFrame(
        {"driverId": [1, "12", None, "invalid"]}
    )

    assert max_numeric_id(df, "driverId") == 12


def test_max_numeric_id_missing_column():
    df = pd.DataFrame(
        {"driverRef": ["senna"]}
    )

    assert max_numeric_id(df, "driverId") == 0


def test_max_numeric_id_empty_table():
    df = pd.DataFrame(
        columns=["driverId"]
    )

    assert max_numeric_id(df, "driverId") == 0


def test_max_numeric_id_all_invalid():
    df = pd.DataFrame(
        {"driverId": [None, "invalid", np.nan]}
    )

    assert max_numeric_id(df, "driverId") == 0


# ------------------------------------------------------------------
# Schema alignment
# ------------------------------------------------------------------

def test_align_columns_preserves_reference_order():
    reference = pd.DataFrame(
        columns=["raceId", "year", "round"]
    )

    rows = [
        {
            "round": 1,
            "year": 2025,
            "raceId": 1126,
        }
    ]

    actual = align_columns(rows, reference)

    expected = pd.DataFrame(
        {
            "raceId": [1126],
            "year": [2025],
            "round": [1],
        }
    )

    assert_frame_equal(actual, expected)


def test_align_columns_fills_missing_columns():
    reference = pd.DataFrame(
        columns=["raceId", "year", "round"]
    )

    rows = [
        {"raceId": 1126, "year": 2025}
    ]

    actual = align_columns(rows, reference)

    expected = pd.DataFrame(
        {
            "raceId": [1126],
            "year": [2025],
            "round": [np.nan],
        }
    )

    assert_frame_equal(actual, expected)


def test_align_columns_drops_extra_columns():
    reference = pd.DataFrame(
        columns=["raceId", "year"]
    )

    rows = [
        {
            "raceId": 1126,
            "year": 2025,
            "unexpected": "extra",
        }
    ]

    actual = align_columns(rows, reference)

    assert list(actual.columns) == [
        "raceId",
        "year",
    ]


def test_align_columns_empty_rows():
    reference = pd.DataFrame(
        columns=["raceId", "year"]
    )

    actual = align_columns([], reference)

    assert actual.empty

    assert list(actual.columns) == [
        "raceId",
        "year",
    ]


def test_align_columns_does_not_modify_inputs():
    reference = pd.DataFrame(
        {"raceId": [1125], "year": [2024]}
    )

    rows = [{"raceId": 1126}]

    reference_before = reference.copy(deep=True)

    align_columns(rows, reference)

    assert_frame_equal(reference, reference_before)
    assert rows == [{"raceId": 1126}]


# ------------------------------------------------------------------
# Append and deduplication
# ------------------------------------------------------------------

def test_append_unique_nonoverlapping_rows():
    base = pd.DataFrame(
        {"raceId": [1, 2], "year": [2024, 2024]}
    )

    addition = pd.DataFrame(
        {"raceId": [3, 4], "year": [2025, 2025]}
    )

    expected = pd.DataFrame(
        {
            "raceId": [1, 2, 3, 4],
            "year": [2024, 2024, 2025, 2025],
        }
    )

    actual = append_unique(
        base,
        addition,
        subset=["raceId"],
    )

    assert_frame_equal(actual, expected)


def test_append_unique_preserves_existing_records():
    base = pd.DataFrame(
        {"raceId": [1, 2], "year": [2024, 2024]}
    )

    addition = pd.DataFrame(
        {"raceId": [2, 3], "year": [2025, 2025]}
    )

    expected = pd.DataFrame(
        {
            "raceId": [1, 2, 3],
            "year": [2024, 2024, 2025],
        }
    )

    actual = append_unique(
        base,
        addition,
        subset=["raceId"],
    )

    assert_frame_equal(actual, expected)


def test_append_unique_composite_key():
    base = pd.DataFrame(
        {
            "raceId": [1, 1],
            "driverId": [10, 20],
            "position": [1, 2],
        }
    )

    addition = pd.DataFrame(
        {
            "raceId": [1, 2],
            "driverId": [10, 10],
            "position": [3, 1],
        }
    )

    expected = pd.DataFrame(
        {
            "raceId": [1, 1, 2],
            "driverId": [10, 20, 10],
            "position": [1, 2, 1],
        }
    )

    actual = append_unique(
        base,
        addition,
        subset=["raceId", "driverId"],
    )

    assert_frame_equal(actual, expected)


def test_append_unique_duplicates_within_addition():
    base = pd.DataFrame(
        {"raceId": [1], "year": [2024]}
    )

    addition = pd.DataFrame(
        {"raceId": [2, 2], "year": [2025, 2026]}
    )

    expected = pd.DataFrame(
        {"raceId": [1, 2], "year": [2024, 2025]}
    )

    actual = append_unique(
        base,
        addition,
        subset=["raceId"],
    )

    assert_frame_equal(actual, expected)


def test_append_unique_resets_index():
    base = pd.DataFrame(
        {"raceId": [1, 2]},
        index=[10, 20],
    )

    addition = pd.DataFrame(
        {"raceId": [3]},
        index=[30],
    )

    actual = append_unique(
        base,
        addition,
        subset=["raceId"],
    )

    assert list(actual.index) == [0, 1, 2]


def test_append_unique_empty_addition():
    base = pd.DataFrame(
        {"raceId": [1, 2]},
        index=[10, 20],
    )

    addition = pd.DataFrame(
        columns=["raceId"]
    )

    actual = append_unique(
        base,
        addition,
        subset=["raceId"],
    )

    assert_frame_equal(actual, base)
    assert actual is not base


def test_append_unique_does_not_modify_inputs():
    base = pd.DataFrame(
        {"raceId": [1, 2]}
    )

    addition = pd.DataFrame(
        {"raceId": [2, 3]}
    )

    base_before = base.copy(deep=True)
    addition_before = addition.copy(deep=True)

    append_unique(
        base,
        addition,
        subset=["raceId"],
    )

    assert_frame_equal(base, base_before)
    assert_frame_equal(addition, addition_before)
