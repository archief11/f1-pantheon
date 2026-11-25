"""Synthetic tests for modern teammate observation construction."""

import numpy as np
import pandas as pd
import pytest

from pantheon.features.observations import (
    PAIR_COLUMNS,
    build_pair_and_level_data,
    build_pace_observations,
    build_qualifying_observations,
    build_modern_observations,
)


# ==========================================================
# Synthetic observation helpers
# ==========================================================


def make_row(
    driver_id,
    *,
    race_id=100,
    year=2026,
    constructor_id=10,
    driver=None,
    session="q1",
    y=0.0,
    tenure_c=0.0,
    weight=1.0,
):
    """Construct one synthetic driver-level observation."""

    return {
        "raceId": race_id,
        "year": year,
        "constructorId": constructor_id,
        "driverId": driver_id,
        "driver": (
            f"driver_{driver_id}"
            if driver is None
            else driver
        ),
        "session": session,
        "y_pace": float(y),
        "y_quali": float(y),
        "pace_weight": float(weight),
        "quali_weight": float(weight),
        "tenure_c": float(tenure_c),
    }


def make_pair(**kwargs):
    """Construct a valid two-driver observation group."""

    return [
        make_row(
            1,
            y=2.0,
            tenure_c=0.25,
            weight=0.75,
            **kwargs,
        ),
        make_row(
            2,
            y=-1.0,
            tenure_c=-0.125,
            weight=1.25,
            **kwargs,
        ),
    ]


def build_generic(rows, *, include_session=False):
    """Invoke the generic builder on synthetic observations."""

    if isinstance(rows, pd.DataFrame):
        df = rows
    else:
        df = pd.DataFrame(rows)

    return build_pair_and_level_data(
        df,
        y_col="y_pace",
        individual_weight_col="pace_weight",
        session_col=(
            "session"
            if include_session
            else None
        ),
    )


# ==========================================================
# Output schemas and metadata
# ==========================================================


@pytest.mark.parametrize(
    "include_session",
    [False, True],
)
def test_generic_output_columns(include_session):

    contrast, level = build_generic(
        make_pair(),
        include_session=include_session,
    )

    expected_base = list(PAIR_COLUMNS)

    if include_session:
        expected_base.append("session")

    assert list(contrast.columns) == expected_base + [
        "y",
        "tenure_diff",
        "weight",
    ]

    assert list(level.columns) == expected_base + [
        "y",
        "tenure_mean",
        "weight",
    ]


@pytest.mark.parametrize(
    "include_session,expected_columns",
    [
        (False, 10),
        (True, 11),
    ],
)
def test_generic_output_shape(
    include_session,
    expected_columns,
):

    contrast, level = build_generic(
        make_pair(),
        include_session=include_session,
    )

    assert contrast.shape == (1, expected_columns)
    assert level.shape == (1, expected_columns)


@pytest.mark.parametrize(
    "column",
    [
        "raceId",
        "year",
        "constructorId",
        "driverId_a",
        "driverId_b",
    ],
)
def test_generic_integer_metadata(column):

    contrast, level = build_generic(
        make_pair()
    )

    assert pd.api.types.is_integer_dtype(
        contrast[column]
    )

    assert pd.api.types.is_integer_dtype(
        level[column]
    )


@pytest.mark.parametrize(
    "table_index,column",
    [
        (0, "y"),
        (0, "tenure_diff"),
        (0, "weight"),
        (1, "y"),
        (1, "tenure_mean"),
        (1, "weight"),
    ],
)
def test_generic_float_columns(table_index, column):

    tables = build_generic(
        make_pair()
    )

    assert tables[table_index][column].dtype == np.dtype(
        "float64"
    )


def test_generic_metadata_preserved():

    rows = make_pair(
        race_id=1234,
        year=2025,
        constructor_id=42,
        session="q2",
    )

    contrast, level = build_generic(
        rows,
        include_session=True,
    )

    for table in (contrast, level):

        row = table.iloc[0]

        assert row["raceId"] == 1234
        assert row["year"] == 2025
        assert row["constructorId"] == 42
        assert row["session"] == "q2"

        assert row["driverId_a"] == 1
        assert row["driverId_b"] == 2

        assert row["driver_a"] == "driver_1"
        assert row["driver_b"] == "driver_2"


def test_generic_driver_names_preserved():

    rows = [
        make_row(10, driver="alpha"),
        make_row(20, driver="beta"),
    ]

    contrast, level = build_generic(rows)

    for table in (contrast, level):

        assert table.iloc[0]["driver_a"] == "alpha"
        assert table.iloc[0]["driver_b"] == "beta"


# ==========================================================
# Performance and familiarity arithmetic
# ==========================================================


@pytest.mark.parametrize(
    "ya,yb,expected",
    [
        (2.0, -1.0, 3.0),
        (-1.0, 2.0, -3.0),
        (1.5, 1.5, 0.0),
        (-2.0, -3.0, 1.0),
        (0.0, 0.0, 0.0),
        (4.0, -4.0, 8.0),
    ],
)
def test_performance_contrast(ya, yb, expected):

    rows = [
        make_row(1, y=ya),
        make_row(2, y=yb),
    ]

    contrast, _ = build_generic(rows)

    assert contrast.iloc[0]["y"] == expected


@pytest.mark.parametrize(
    "ya,yb,expected",
    [
        (2.0, -1.0, 0.5),
        (-1.0, 2.0, 0.5),
        (1.5, 1.5, 1.5),
        (-2.0, -3.0, -2.5),
        (0.0, 0.0, 0.0),
        (4.0, -4.0, 0.0),
    ],
)
def test_performance_level(ya, yb, expected):

    rows = [
        make_row(1, y=ya),
        make_row(2, y=yb),
    ]

    _, level = build_generic(rows)

    assert level.iloc[0]["y"] == expected


@pytest.mark.parametrize(
    "ta,tb,expected",
    [
        (0.25, -0.125, 0.375),
        (-0.125, 0.25, -0.375),
        (0.5, 0.5, 0.0),
        (0.0, 0.0, 0.0),
    ],
)
def test_familiarity_contrast(ta, tb, expected):

    rows = [
        make_row(1, tenure_c=ta),
        make_row(2, tenure_c=tb),
    ]

    contrast, _ = build_generic(rows)

    assert contrast.iloc[0]["tenure_diff"] == expected


@pytest.mark.parametrize(
    "ta,tb,expected",
    [
        (0.25, -0.125, 0.0625),
        (-0.125, 0.25, 0.0625),
        (0.5, 0.5, 0.5),
        (0.0, 0.0, 0.0),
    ],
)
def test_familiarity_level(ta, tb, expected):

    rows = [
        make_row(1, tenure_c=ta),
        make_row(2, tenure_c=tb),
    ]

    _, level = build_generic(rows)

    assert level.iloc[0]["tenure_mean"] == expected


def test_centered_familiarity_used_instead_of_raw():

    df = pd.DataFrame(make_pair())

    df["tenure_raw"] = [0.9, 0.8]

    contrast, level = build_generic(df)

    assert contrast.iloc[0]["tenure_diff"] == 0.375

    assert level.iloc[0]["tenure_mean"] == 0.0625


def test_level_is_not_reliability_weighted():

    rows = [
        make_row(
            1,
            y=4.0,
            tenure_c=0.5,
            weight=0.5,
        ),
        make_row(
            2,
            y=0.0,
            tenure_c=0.0,
            weight=1.5,
        ),
    ]

    _, level = build_generic(rows)

    assert level.iloc[0]["y"] == 2.0

    assert level.iloc[0]["tenure_mean"] == 0.25

    # Reliability-weighted means would instead be
    # 1.0 and 0.125, respectively.


# ==========================================================
# Harmonic reliability weighting
# ==========================================================


@pytest.mark.parametrize(
    "wa,wb,expected",
    [
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
        (0.5, 1.5, 0.75),
        (1.5, 0.5, 0.75),
        (1.0, 2.0, 4.0 / 3.0),
        (1.0 / 3.0, 0.5, 0.4),
        (0.6, 1.4, 0.84),
    ],
)
def test_harmonic_pair_weight(wa, wb, expected):

    rows = [
        make_row(1, weight=wa),
        make_row(2, weight=wb),
    ]

    contrast, level = build_generic(rows)

    assert contrast.iloc[0]["weight"] == pytest.approx(
        expected,
        rel=1e-15,
        abs=0.0,
    )

    assert level.iloc[0]["weight"] == contrast.iloc[0]["weight"]


def test_weight_does_not_change_performance_contrast():

    rows = [
        make_row(1, y=3.0, weight=0.6),
        make_row(2, y=-2.0, weight=1.4),
    ]

    contrast, _ = build_generic(rows)

    assert contrast.iloc[0]["y"] == 5.0


# ==========================================================
# Driver orientation
# ==========================================================


def test_driver_orientation_uses_numeric_id():

    rows = [
        make_row(10, y=2.0, driver="alpha"),
        make_row(2, y=-1.0, driver="zeta"),
    ]

    contrast, level = build_generic(rows)

    for table in (contrast, level):

        assert table.iloc[0]["driverId_a"] == 2
        assert table.iloc[0]["driverId_b"] == 10

        assert table.iloc[0]["driver_a"] == "zeta"
        assert table.iloc[0]["driver_b"] == "alpha"

    assert contrast.iloc[0]["y"] == -3.0


def test_reversed_input_order_preserves_orientation():

    rows = make_pair()

    forward = build_generic(rows)
    reversed_order = build_generic(rows[::-1])

    for actual, expected in zip(
        reversed_order,
        forward,
    ):

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_exact=True,
        )


# ==========================================================
# Pair eligibility and exclusion rules
# ==========================================================


@pytest.mark.parametrize(
    "driver_ids",
    [
        [1],
        [1, 1],
        [1, 2, 3],
        [1, 1, 2],
        [1, 2, 2],
        [1, 1, 2, 2],
        [1, 2, 3, 4],
    ],
)
def test_ineligible_groups_excluded(driver_ids):

    rows = [
        make_row(driver_id)
        for driver_id in driver_ids
    ]

    contrast, level = build_generic(rows)

    assert contrast.empty
    assert level.empty


def test_exactly_two_distinct_drivers_retained():

    rows = [
        make_row(1),
        make_row(2),
    ]

    contrast, level = build_generic(rows)

    assert len(contrast) == 1
    assert len(level) == 1


def test_distinct_driver_ids_with_same_name_retained():

    rows = [
        make_row(1, driver="same_name"),
        make_row(2, driver="same_name"),
    ]

    contrast, level = build_generic(rows)

    assert len(contrast) == 1
    assert len(level) == 1


def test_same_driver_id_with_different_names_excluded():

    rows = [
        make_row(1, driver="first_name"),
        make_row(1, driver="second_name"),
    ]

    contrast, level = build_generic(rows)

    assert contrast.empty
    assert level.empty


def test_valid_group_survives_invalid_neighbouring_groups():

    rows = make_pair(constructor_id=10)

    rows += [
        make_row(3, constructor_id=20),
        make_row(4, constructor_id=30),
        make_row(5, constructor_id=30),
        make_row(6, constructor_id=30),
        make_row(7, constructor_id=40),
        make_row(7, constructor_id=40),
    ]

    contrast, level = build_generic(rows)

    assert len(contrast) == 1
    assert len(level) == 1

    assert contrast.iloc[0]["constructorId"] == 10
    assert level.iloc[0]["constructorId"] == 10


# ==========================================================
# Grouping boundaries
# ==========================================================


@pytest.mark.parametrize(
    "field,value",
    [
        ("race_id", 101),
        ("year", 2025),
        ("constructor_id", 20),
    ],
)
def test_drivers_not_paired_across_group_boundaries(
    field,
    value,
):

    rows = [
        make_row(1),
        make_row(2, **{field: value}),
    ]

    contrast, level = build_generic(rows)

    assert contrast.empty
    assert level.empty


def test_drivers_not_paired_across_sessions():

    rows = [
        make_row(1, session="q1"),
        make_row(2, session="q2"),
    ]

    contrast, level = build_generic(
        rows,
        include_session=True,
    )

    assert contrast.empty
    assert level.empty


def test_session_ignored_when_not_grouping():

    rows = [
        make_row(1, session="q1"),
        make_row(2, session="q2"),
    ]

    contrast, level = build_generic(
        rows,
        include_session=False,
    )

    assert len(contrast) == 1
    assert len(level) == 1

    assert "session" not in contrast.columns
    assert "session" not in level.columns


def test_multiple_valid_sessions_retained():

    rows = (
        make_pair(session="q1")
        + make_pair(session="q2")
        + make_pair(session="q3")
    )

    contrast, level = build_generic(
        rows,
        include_session=True,
    )

    assert contrast["session"].tolist() == [
        "q1", "q2", "q3",
    ]

    assert level["session"].tolist() == [
        "q1", "q2", "q3",
    ]


@pytest.mark.parametrize(
    "field",
    [
        "race_id",
        "year",
        "constructor_id",
    ],
)
def test_missing_group_key_excluded(field):

    rows = make_pair(
        **{field: np.nan}
    )

    contrast, level = build_generic(rows)

    assert contrast.empty
    assert level.empty


def test_missing_session_key_excluded():

    rows = make_pair(session=None)

    contrast, level = build_generic(
        rows,
        include_session=True,
    )

    assert contrast.empty
    assert level.empty


# ==========================================================
# Ordering and index construction
# ==========================================================


def test_groups_sorted_by_production_keys():

    rows = (
        make_pair(
            race_id=200,
            constructor_id=20,
        )
        + make_pair(
            race_id=100,
            constructor_id=20,
        )
        + make_pair(
            race_id=100,
            constructor_id=10,
        )
    )

    contrast, level = build_generic(rows)

    expected = [
        (100, 2026, 10),
        (100, 2026, 20),
        (200, 2026, 20),
    ]

    for table in (contrast, level):

        actual = list(
            table[
                [
                    "raceId",
                    "year",
                    "constructorId",
                ]
            ].itertuples(
                index=False,
                name=None,
            )
        )

        assert actual == expected


def test_sessions_sorted_by_production_keys():

    rows = (
        make_pair(session="q3")
        + make_pair(session="q1")
        + make_pair(session="q2")
    )

    contrast, level = build_generic(
        rows,
        include_session=True,
    )

    for table in (contrast, level):

        assert table["session"].tolist() == [
            "q1", "q2", "q3",
        ]


def test_generic_outputs_have_fresh_range_index():

    df = pd.DataFrame(
        make_pair(constructor_id=10)
        + make_pair(constructor_id=20)
    )

    df.index = [50, 100, 200, 300]

    contrast, level = build_generic(df)

    for table in (contrast, level):

        assert isinstance(
            table.index,
            pd.RangeIndex,
        )

        assert table.index.equals(
            pd.RangeIndex(2)
        )


def test_pair_and_level_metadata_aligned():

    rows = (
        make_pair(session="q1")
        + make_pair(session="q2")
    )

    contrast, level = build_generic(
        rows,
        include_session=True,
    )

    columns = list(PAIR_COLUMNS) + ["session"]

    pd.testing.assert_frame_equal(
        contrast[columns],
        level[columns],
        check_exact=True,
    )


# ==========================================================
# Empty input behaviour
# ==========================================================


@pytest.mark.parametrize(
    "include_session",
    [False, True],
)
def test_empty_input_preserves_output_schema(
    include_session,
):

    df = pd.DataFrame(
        make_pair()
    ).iloc[:0].copy()

    contrast, level = build_generic(
        df,
        include_session=include_session,
    )

    columns = list(PAIR_COLUMNS)

    if include_session:
        columns.append("session")

    assert contrast.empty
    assert level.empty

    assert list(contrast.columns) == columns + [
        "y",
        "tenure_diff",
        "weight",
    ]

    assert list(level.columns) == columns + [
        "y",
        "tenure_mean",
        "weight",
    ]


@pytest.mark.parametrize(
    "include_session",
    [False, True],
)
def test_all_excluded_groups_preserve_output_schema(
    include_session,
):

    contrast, level = build_generic(
        [make_row(1)],
        include_session=include_session,
    )

    columns = list(PAIR_COLUMNS)

    if include_session:
        columns.append("session")

    assert contrast.empty
    assert level.empty

    assert list(contrast.columns) == columns + [
        "y",
        "tenure_diff",
        "weight",
    ]

    assert list(level.columns) == columns + [
        "y",
        "tenure_mean",
        "weight",
    ]


# ==========================================================
# Race-pace observation wrapper
# ==========================================================


def test_pace_wrapper_matches_generic_builder():

    df = pd.DataFrame(
        make_pair(constructor_id=10)
        + make_pair(constructor_id=20)
    )

    expected = build_pair_and_level_data(
        df,
        y_col="y_pace",
        individual_weight_col="pace_weight",
    )

    actual = build_pace_observations(df)

    for actual_table, expected_table in zip(
        actual,
        expected,
    ):

        pd.testing.assert_frame_equal(
            actual_table,
            expected_table,
            check_exact=True,
            check_dtype=True,
        )


@pytest.mark.parametrize(
    "wa,wb,expected",
    [
        (0.6, 1.4, 0.84),
        (0.5, 1.5, 0.75),
        (1.0, 1.0, 1.0),
        (1.4, 1.4, 1.4),
    ],
)
def test_pace_wrapper_retains_harmonic_weights(
    wa,
    wb,
    expected,
):

    df = pd.DataFrame(
        [
            make_row(1, weight=wa),
            make_row(2, weight=wb),
        ]
    )

    contrast, level = build_pace_observations(df)

    for table in (contrast, level):

        assert table.iloc[0]["weight"] == pytest.approx(
            expected,
            rel=1e-15,
            abs=0.0,
        )


def test_pace_wrapper_uses_pace_specific_columns():

    df = pd.DataFrame(make_pair())

    df["y_pace"] = [3.0, -1.0]
    df["y_quali"] = [-2.0, 4.0]

    df["pace_weight"] = [0.5, 1.5]
    df["quali_weight"] = [1.0, 1.0]

    contrast, level = build_pace_observations(df)

    assert contrast.iloc[0]["y"] == 4.0
    assert level.iloc[0]["y"] == 1.0

    assert contrast.iloc[0]["weight"] == pytest.approx(
        0.75
    )

    assert level.iloc[0]["weight"] == pytest.approx(
        0.75
    )


def test_pace_wrapper_does_not_require_qualifying_columns():

    df = pd.DataFrame(make_pair()).drop(
        columns=[
            "session",
            "y_quali",
            "quali_weight",
        ]
    )

    contrast, level = build_pace_observations(df)

    assert len(contrast) == 1
    assert len(level) == 1

    assert "session" not in contrast.columns
    assert "session" not in level.columns


def test_pace_wrapper_does_not_normalise_across_races():

    df = pd.DataFrame(
        make_pair(race_id=100)
        + make_pair(race_id=101)
        + make_pair(race_id=102)
    )

    contrast, level = build_pace_observations(df)

    expected = 2.0 / (
        1.0 / 0.75 + 1.0 / 1.25
    )

    for table in (contrast, level):

        np.testing.assert_array_equal(
            table["weight"].to_numpy(),
            np.full(3, expected),
        )


def test_pace_wrapper_excludes_unpaired_drivers():

    df = pd.DataFrame(
        make_pair(constructor_id=10)
        + [
            make_row(
                3,
                constructor_id=20,
            )
        ]
    )

    contrast, level = build_pace_observations(df)

    assert contrast["constructorId"].tolist() == [10]
    assert level["constructorId"].tolist() == [10]


def test_pace_wrapper_empty_input():

    df = pd.DataFrame(
        make_pair()
    ).iloc[:0].copy()

    contrast, level = build_pace_observations(df)

    assert contrast.empty
    assert level.empty

    assert list(contrast.columns) == list(PAIR_COLUMNS) + [
        "y",
        "tenure_diff",
        "weight",
    ]

    assert list(level.columns) == list(PAIR_COLUMNS) + [
        "y",
        "tenure_mean",
        "weight",
    ]


# ==========================================================
# Qualifying contrast normalisation
# ==========================================================


@pytest.mark.parametrize(
    "sessions",
    [
        ["q1"],
        ["q1", "q2"],
        ["q1", "q2", "q3"],
        ["q1", "q3"],
        ["q2"],
        ["q2", "q3"],
        ["q3"],
    ],
)
def test_qualifying_inverse_common_session_weights(
    sessions,
):

    rows = []

    for session in sessions:

        rows.extend(
            make_pair(session=session)
        )

    df = pd.DataFrame(rows)

    contrast, _ = build_qualifying_observations(df)

    assert len(contrast) == len(sessions)

    assert contrast["session"].tolist() == sorted(
        sessions
    )

    np.testing.assert_array_equal(
        contrast["weight"].to_numpy(),
        np.full(
            len(sessions),
            1.0 / len(sessions),
        ),
    )

    assert contrast["weight"].sum() == pytest.approx(
        1.0
    )


def test_qualifying_weights_override_harmonic_weights():

    df = pd.DataFrame(
        [
            make_row(
                1,
                session="q1",
                weight=0.5,
            ),
            make_row(
                2,
                session="q1",
                weight=1.0,
            ),
        ]
    )

    generic_contrast, generic_level = (
        build_pair_and_level_data(
            df,
            y_col="y_quali",
            individual_weight_col="quali_weight",
            session_col="session",
        )
    )

    contrast, level = build_qualifying_observations(df)

    assert generic_contrast.iloc[0]["weight"] == (
        pytest.approx(2.0 / 3.0)
    )

    assert generic_level.iloc[0]["weight"] == (
        pytest.approx(2.0 / 3.0)
    )

    assert contrast.iloc[0]["weight"] == 1.0
    assert level.iloc[0]["weight"] == 1.0


def test_qualifying_weights_independent_of_individual_weights():

    df = pd.DataFrame(
        make_pair(session="q1")
        + make_pair(session="q2")
        + make_pair(session="q3")
    )

    changed = df.copy(deep=True)

    changed["quali_weight"] = [
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
    ]

    original_tables = build_qualifying_observations(df)

    changed_tables = build_qualifying_observations(
        changed
    )

    for actual, expected in zip(
        changed_tables,
        original_tables,
    ):

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_exact=True,
        )


def test_qualifying_normalisation_separate_by_constructor():

    df = pd.DataFrame(
        make_pair(
            constructor_id=10,
            session="q1",
        )
        + make_pair(
            constructor_id=10,
            session="q2",
        )
        + make_pair(
            constructor_id=20,
            session="q1",
        )
    )

    contrast, _ = build_qualifying_observations(df)

    assert contrast["weight"].tolist() == [
        0.5,
        0.5,
        1.0,
    ]

    totals = contrast.groupby(
        "constructorId"
    )["weight"].sum()

    assert totals.to_dict() == {
        10: 1.0,
        20: 1.0,
    }


def test_qualifying_normalisation_separate_by_race():

    df = pd.DataFrame(
        make_pair(
            race_id=100,
            session="q1",
        )
        + make_pair(
            race_id=100,
            session="q2",
        )
        + make_pair(
            race_id=101,
            session="q1",
        )
    )

    contrast, _ = build_qualifying_observations(df)

    assert contrast["weight"].tolist() == [
        0.5,
        0.5,
        1.0,
    ]

    totals = contrast.groupby(
        "raceId"
    )["weight"].sum()

    assert totals.to_dict() == {
        100: 1.0,
        101: 1.0,
    }


def test_qualifying_normalisation_with_changing_driver_pairs():

    rows = [
        make_row(1, session="q1"),
        make_row(2, session="q1"),
        make_row(1, session="q2"),
        make_row(3, session="q2"),
        make_row(2, session="q3"),
        make_row(3, session="q3"),
    ]

    df = pd.DataFrame(rows)

    contrast, level = build_qualifying_observations(df)

    assert len(contrast) == 3

    assert contrast["driverId_a"].tolist() == [
        1, 1, 2,
    ]

    assert contrast["driverId_b"].tolist() == [
        2, 3, 3,
    ]

    np.testing.assert_array_equal(
        contrast["weight"].to_numpy(),
        np.full(3, 1.0 / 3.0),
    )

    assert contrast["weight"].sum() == pytest.approx(
        1.0
    )

    assert len(level) == 1

    assert level.iloc[0]["driverId_a"] == 1
    assert level.iloc[0]["driverId_b"] == 2


# ==========================================================
# Qualifying pair eligibility and normalisation denominator
# ==========================================================


def test_unpaired_session_not_counted_in_denominator():

    df = pd.DataFrame(
        make_pair(session="q1")
        + [
            make_row(1, session="q2"),
        ]
    )

    contrast, level = build_qualifying_observations(df)

    assert contrast["session"].tolist() == ["q1"]

    assert contrast["weight"].tolist() == [1.0]

    assert level["weight"].tolist() == [1.0]


def test_three_driver_session_not_counted_in_denominator():

    df = pd.DataFrame(
        make_pair(session="q1")
        + [
            make_row(1, session="q2"),
            make_row(2, session="q2"),
            make_row(3, session="q2"),
        ]
        + make_pair(session="q3")
    )

    contrast, level = build_qualifying_observations(df)

    assert contrast["session"].tolist() == [
        "q1",
        "q3",
    ]

    assert contrast["weight"].tolist() == [
        0.5,
        0.5,
    ]

    assert level["session"].tolist() == ["q1"]


def test_duplicate_driver_session_not_counted_in_denominator():

    df = pd.DataFrame(
        make_pair(session="q1")
        + [
            make_row(1, session="q2"),
            make_row(1, session="q2"),
            make_row(2, session="q2"),
        ]
    )

    contrast, _ = build_qualifying_observations(df)

    assert contrast["session"].tolist() == ["q1"]

    assert contrast["weight"].tolist() == [1.0]


def test_unpaired_q1_does_not_prevent_later_contrasts():

    df = pd.DataFrame(
        [
            make_row(1, session="q1"),
        ]
        + make_pair(session="q2")
        + make_pair(session="q3")
    )

    contrast, level = build_qualifying_observations(df)

    assert contrast["session"].tolist() == [
        "q2",
        "q3",
    ]

    assert contrast["weight"].tolist() == [
        0.5,
        0.5,
    ]

    assert level.empty


# ==========================================================
# Qualifying level selection and weighting
# ==========================================================


@pytest.mark.parametrize(
    "sessions",
    [
        ["q1"],
        ["q1", "q2"],
        ["q1", "q2", "q3"],
        ["q1", "q3"],
    ],
)
def test_q1_level_has_unit_weight(sessions):

    rows = []

    for session in sessions:

        rows.extend(
            make_pair(session=session)
        )

    df = pd.DataFrame(rows)

    _, level = build_qualifying_observations(df)

    assert len(level) == 1

    assert level.iloc[0]["session"] == "q1"

    assert level.iloc[0]["weight"] == 1.0


@pytest.mark.parametrize(
    "sessions",
    [
        ["q2"],
        ["q3"],
        ["q2", "q3"],
    ],
)
def test_no_q1_produces_empty_level_table(sessions):

    rows = []

    for session in sessions:

        rows.extend(
            make_pair(session=session)
        )

    df = pd.DataFrame(rows)

    contrast, level = build_qualifying_observations(df)

    assert len(contrast) == len(sessions)

    assert level.empty

    assert list(level.columns) == (
        list(PAIR_COLUMNS)
        + [
            "session",
            "y",
            "tenure_mean",
            "weight",
        ]
    )


def test_q1_level_uses_q1_performance_only():

    rows = [
        make_row(
            1,
            session="q1",
            y=2.0,
            tenure_c=0.25,
        ),
        make_row(
            2,
            session="q1",
            y=0.0,
            tenure_c=-0.125,
        ),
        make_row(
            1,
            session="q2",
            y=-4.0,
            tenure_c=-0.5,
        ),
        make_row(
            2,
            session="q2",
            y=-2.0,
            tenure_c=-0.25,
        ),
    ]

    df = pd.DataFrame(rows)

    _, level = build_qualifying_observations(df)

    assert len(level) == 1

    assert level.iloc[0]["y"] == 1.0

    assert level.iloc[0]["tenure_mean"] == 0.0625


def test_q1_level_preserves_filtered_indices():

    rows = (
        make_pair(
            constructor_id=10,
            session="q1",
        )
        + make_pair(
            constructor_id=10,
            session="q2",
        )
        + make_pair(
            constructor_id=10,
            session="q3",
        )
        + make_pair(
            constructor_id=20,
            session="q1",
        )
        + make_pair(
            constructor_id=20,
            session="q2",
        )
        + make_pair(
            constructor_id=30,
            session="q1",
        )
    )

    df = pd.DataFrame(rows)

    contrast, level = build_qualifying_observations(df)

    assert contrast.index.tolist() == [
        0, 1, 2, 3, 4, 5,
    ]

    assert level.index.tolist() == [
        0, 3, 5,
    ]

    assert not isinstance(
        level.index,
        pd.RangeIndex,
    )

    assert level.index.equals(
        contrast.loc[
            contrast["session"].eq("q1")
        ].index
    )


def test_q1_level_metadata_matches_q1_contrast():

    df = pd.DataFrame(
        make_pair(session="q1")
        + make_pair(session="q2")
        + make_pair(session="q3")
    )

    contrast, level = build_qualifying_observations(df)

    columns = list(PAIR_COLUMNS) + ["session"]

    pd.testing.assert_frame_equal(
        level[columns],
        contrast.loc[
            contrast["session"].eq("q1"),
            columns,
        ],
        check_exact=True,
    )


# ==========================================================
# Qualifying wrapper composition and schemas
# ==========================================================


def test_qualifying_wrapper_uses_qualifying_columns():

    df = pd.DataFrame(make_pair())

    df["y_pace"] = [4.0, -4.0]

    df["y_quali"] = [-1.0, 3.0]

    contrast, level = build_qualifying_observations(df)

    assert contrast.iloc[0]["y"] == -4.0

    assert level.iloc[0]["y"] == 1.0


def test_qualifying_wrapper_does_not_require_pace_columns():

    df = pd.DataFrame(
        make_pair(session="q1")
        + make_pair(session="q2")
    ).drop(
        columns=[
            "y_pace",
            "pace_weight",
        ]
    )

    contrast, level = build_qualifying_observations(df)

    assert len(contrast) == 2
    assert len(level) == 1


def test_qualifying_wrapper_preserves_non_weight_features():

    df = pd.DataFrame(
        make_pair(session="q1")
        + make_pair(session="q2")
        + make_pair(session="q3")
    )

    generic_contrast, generic_level = (
        build_pair_and_level_data(
            df,
            y_col="y_quali",
            individual_weight_col="quali_weight",
            session_col="session",
        )
    )

    contrast, level = build_qualifying_observations(df)

    pd.testing.assert_frame_equal(
        contrast.drop(columns="weight"),
        generic_contrast.drop(columns="weight"),
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        level.drop(columns="weight"),
        generic_level.loc[
            generic_level["session"].eq("q1")
        ].drop(columns="weight"),
        check_exact=True,
    )


def test_qualifying_wrapper_empty_input():

    df = pd.DataFrame(
        make_pair()
    ).iloc[:0].copy()

    contrast, level = build_qualifying_observations(df)

    assert contrast.empty
    assert level.empty

    columns = list(PAIR_COLUMNS) + ["session"]

    assert list(contrast.columns) == columns + [
        "y",
        "tenure_diff",
        "weight",
    ]

    assert list(level.columns) == columns + [
        "y",
        "tenure_mean",
        "weight",
    ]


def test_qualifying_wrapper_all_groups_excluded():

    df = pd.DataFrame(
        [
            make_row(1, session="q1"),
            make_row(1, session="q2"),
            make_row(2, session="q3"),
        ]
    )

    contrast, level = build_qualifying_observations(df)

    assert contrast.empty
    assert level.empty


@pytest.mark.parametrize(
    "table_index",
    [0, 1],
)
def test_qualifying_wrapper_weight_dtype(table_index):

    df = pd.DataFrame(
        make_pair(session="q1")
        + make_pair(session="q2")
    )

    tables = build_qualifying_observations(df)

    assert tables[table_index]["weight"].dtype == np.dtype(
        "float64"
    )


# ==========================================================
# Combined modern observation builder
# ==========================================================


MODERN_TABLE_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)


@pytest.fixture
def modern_inputs():
    """Construct independent pace and qualifying inputs."""

    df_pace = pd.DataFrame(
        make_pair(constructor_id=10)
        + make_pair(constructor_id=20)
    ).drop(
        columns=[
            "session",
            "y_quali",
            "quali_weight",
        ]
    )

    df_quali = pd.DataFrame(
        make_pair(
            constructor_id=10,
            session="q1",
        )
        + make_pair(
            constructor_id=10,
            session="q2",
        )
        + make_pair(
            constructor_id=10,
            session="q3",
        )
        + make_pair(
            constructor_id=20,
            session="q1",
        )
    ).drop(
        columns=[
            "y_pace",
            "pace_weight",
        ]
    )

    return df_pace, df_quali


def test_combined_builder_returns_dictionary(modern_inputs):

    df_pace, df_quali = modern_inputs

    result = build_modern_observations(
        df_pace,
        df_quali,
    )

    assert isinstance(result, dict)


def test_combined_builder_table_names_and_order(modern_inputs):

    df_pace, df_quali = modern_inputs

    result = build_modern_observations(
        df_pace,
        df_quali,
    )

    assert tuple(result) == MODERN_TABLE_NAMES


@pytest.mark.parametrize(
    "name",
    MODERN_TABLE_NAMES,
)
def test_combined_builder_returns_dataframes(
    modern_inputs,
    name,
):

    result = build_modern_observations(
        *modern_inputs
    )

    assert isinstance(
        result[name],
        pd.DataFrame,
    )


@pytest.mark.parametrize(
    "name,expected_shape",
    [
        ("pace_contrast", (2, 10)),
        ("pace_level", (2, 10)),
        ("q_contrast", (4, 11)),
        ("q1_level", (2, 11)),
    ],
)
def test_combined_builder_output_shapes(
    modern_inputs,
    name,
    expected_shape,
):

    result = build_modern_observations(
        *modern_inputs
    )

    assert result[name].shape == expected_shape


@pytest.mark.parametrize(
    "name",
    MODERN_TABLE_NAMES,
)
def test_combined_builder_matches_individual_wrappers(
    modern_inputs,
    name,
):

    df_pace, df_quali = modern_inputs

    pace_contrast, pace_level = (
        build_pace_observations(df_pace)
    )

    q_contrast, q1_level = (
        build_qualifying_observations(df_quali)
    )

    expected = {
        "pace_contrast": pace_contrast,
        "pace_level": pace_level,
        "q_contrast": q_contrast,
        "q1_level": q1_level,
    }

    actual = build_modern_observations(
        df_pace,
        df_quali,
    )

    pd.testing.assert_frame_equal(
        actual[name],
        expected[name],
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
    )


@pytest.mark.parametrize(
    "name",
    MODERN_TABLE_NAMES,
)
def test_combined_builder_excludes_model_indices(
    modern_inputs,
    name,
):

    result = build_modern_observations(
        *modern_inputs
    )

    forbidden = {
        "dy_a",
        "dy_b",
        "csy",
    }

    assert forbidden.isdisjoint(
        result[name].columns
    )


# ==========================================================
# Independence of pace and qualifying inputs
# ==========================================================


@pytest.mark.parametrize(
    "name",
    [
        "q_contrast",
        "q1_level",
    ],
)
def test_changing_pace_does_not_change_qualifying(
    modern_inputs,
    name,
):

    df_pace, df_quali = modern_inputs

    original = build_modern_observations(
        df_pace,
        df_quali,
    )

    changed_pace = df_pace.copy(deep=True)

    changed_pace.loc[0, "y_pace"] += 2.0
    changed_pace.loc[0, "tenure_c"] += 0.125

    changed = build_modern_observations(
        changed_pace,
        df_quali,
    )

    pd.testing.assert_frame_equal(
        changed[name],
        original[name],
        check_exact=True,
    )

    assert not changed["pace_contrast"].equals(
        original["pace_contrast"]
    )


@pytest.mark.parametrize(
    "name",
    [
        "pace_contrast",
        "pace_level",
    ],
)
def test_changing_qualifying_does_not_change_pace(
    modern_inputs,
    name,
):

    df_pace, df_quali = modern_inputs

    original = build_modern_observations(
        df_pace,
        df_quali,
    )

    changed_quali = df_quali.copy(deep=True)

    changed_quali.loc[0, "y_quali"] += 2.0
    changed_quali.loc[0, "tenure_c"] += 0.125

    changed = build_modern_observations(
        df_pace,
        changed_quali,
    )

    pd.testing.assert_frame_equal(
        changed[name],
        original[name],
        check_exact=True,
    )

    assert not changed["q_contrast"].equals(
        original["q_contrast"]
    )


# ==========================================================
# Empty input combinations
# ==========================================================


@pytest.mark.parametrize(
    "empty_pace,empty_quali",
    [
        (True, False),
        (False, True),
        (True, True),
        (False, False),
    ],
)
def test_combined_builder_empty_input_combinations(
    modern_inputs,
    empty_pace,
    empty_quali,
):

    df_pace, df_quali = modern_inputs

    if empty_pace:

        df_pace = df_pace.iloc[:0].copy()

    if empty_quali:

        df_quali = df_quali.iloc[:0].copy()

    result = build_modern_observations(
        df_pace,
        df_quali,
    )

    assert tuple(result) == MODERN_TABLE_NAMES

    assert result["pace_contrast"].empty == empty_pace

    assert result["pace_level"].empty == empty_pace

    assert result["q_contrast"].empty == empty_quali

    assert result["q1_level"].empty == empty_quali

    assert result["pace_contrast"].shape[1] == 10

    assert result["pace_level"].shape[1] == 10

    assert result["q_contrast"].shape[1] == 11

    assert result["q1_level"].shape[1] == 11


def test_combined_builder_disjoint_race_coverage(
    modern_inputs,
):

    df_pace, df_quali = modern_inputs

    df_pace = df_pace.copy(deep=True)
    df_quali = df_quali.copy(deep=True)

    df_pace["raceId"] = 100
    df_quali["raceId"] = 200

    result = build_modern_observations(
        df_pace,
        df_quali,
    )

    assert set(
        result["pace_contrast"]["raceId"]
    ) == {100}

    assert set(
        result["pace_level"]["raceId"]
    ) == {100}

    assert set(
        result["q_contrast"]["raceId"]
    ) == {200}

    assert set(
        result["q1_level"]["raceId"]
    ) == {200}


# ==========================================================
# Deterministic construction
# ==========================================================


@pytest.mark.parametrize(
    "name",
    MODERN_TABLE_NAMES,
)
def test_combined_builder_repeatability(
    modern_inputs,
    name,
):

    first = build_modern_observations(
        *modern_inputs
    )

    second = build_modern_observations(
        *modern_inputs
    )

    pd.testing.assert_frame_equal(
        first[name],
        second[name],
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
    )


@pytest.mark.parametrize(
    "seed",
    [0, 42, 123],
)
def test_combined_builder_independent_of_input_order(
    modern_inputs,
    seed,
):

    df_pace, df_quali = modern_inputs

    expected = build_modern_observations(
        df_pace,
        df_quali,
    )

    shuffled_pace = df_pace.sample(
        frac=1.0,
        random_state=seed,
    )

    shuffled_quali = df_quali.sample(
        frac=1.0,
        random_state=seed,
    )

    actual = build_modern_observations(
        shuffled_pace,
        shuffled_quali,
    )

    for name in MODERN_TABLE_NAMES:

        pd.testing.assert_frame_equal(
            actual[name],
            expected[name],
            check_exact=True,
            check_dtype=True,
            check_index_type=True,
        )


# ==========================================================
# Input mutation protection
# ==========================================================


@pytest.mark.parametrize(
    "include_session",
    [False, True],
)
def test_generic_builder_does_not_mutate_input(
    include_session,
):

    rows = make_pair()

    if include_session:

        rows += make_pair(session="q2")

    df = pd.DataFrame(rows)

    df = df.iloc[::-1].copy()

    df.index = np.arange(
        100,
        100 + len(df),
    )

    before = df.copy(deep=True)

    build_generic(
        df,
        include_session=include_session,
    )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
    )


def test_pace_wrapper_does_not_mutate_input(
    modern_inputs,
):

    df_pace, _ = modern_inputs

    before = df_pace.copy(deep=True)

    build_pace_observations(df_pace)

    pd.testing.assert_frame_equal(
        df_pace,
        before,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
    )


def test_qualifying_wrapper_does_not_mutate_input(
    modern_inputs,
):

    _, df_quali = modern_inputs

    before = df_quali.copy(deep=True)

    build_qualifying_observations(df_quali)

    pd.testing.assert_frame_equal(
        df_quali,
        before,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
    )


def test_combined_builder_does_not_mutate_inputs(
    modern_inputs,
):

    df_pace, df_quali = modern_inputs

    pace_before = df_pace.copy(deep=True)
    quali_before = df_quali.copy(deep=True)

    build_modern_observations(
        df_pace,
        df_quali,
    )

    pd.testing.assert_frame_equal(
        df_pace,
        pace_before,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
    )

    pd.testing.assert_frame_equal(
        df_quali,
        quali_before,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
    )


# ==========================================================
# Output independence and protection
# ==========================================================


@pytest.mark.parametrize(
    "name",
    MODERN_TABLE_NAMES,
)
def test_modifying_output_does_not_mutate_inputs(
    modern_inputs,
    name,
):

    df_pace, df_quali = modern_inputs

    pace_before = df_pace.copy(deep=True)
    quali_before = df_quali.copy(deep=True)

    result = build_modern_observations(
        df_pace,
        df_quali,
    )

    table = result[name]

    table.loc[table.index[0], "y"] = 999.0

    table.loc[table.index[0], "driver_a"] = (
        "modified_driver"
    )

    table.loc[table.index[0], "weight"] = 999.0

    pd.testing.assert_frame_equal(
        df_pace,
        pace_before,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        df_quali,
        quali_before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "name",
    MODERN_TABLE_NAMES,
)
def test_modifying_one_output_does_not_mutate_others(
    modern_inputs,
    name,
):

    result = build_modern_observations(
        *modern_inputs
    )

    before = {
        key: table.copy(deep=True)
        for key, table in result.items()
    }

    table = result[name]

    table.loc[table.index[0], "y"] = 999.0

    table.loc[table.index[0], "weight"] = 999.0

    table.loc[table.index[0], "driver_a"] = (
        "modified_driver"
    )

    for other_name in MODERN_TABLE_NAMES:

        if other_name == name:

            continue

        pd.testing.assert_frame_equal(
            result[other_name],
            before[other_name],
            check_exact=True,
        )


@pytest.mark.parametrize(
    "name",
    MODERN_TABLE_NAMES,
)
def test_output_mutation_does_not_affect_future_calls(
    modern_inputs,
    name,
):

    first = build_modern_observations(
        *modern_inputs
    )

    expected = first[name].copy(deep=True)

    table = first[name]

    table.loc[table.index[0], "y"] = 999.0

    table.loc[table.index[0], "weight"] = 999.0

    second = build_modern_observations(
        *modern_inputs
    )

    pd.testing.assert_frame_equal(
        second[name],
        expected,
        check_exact=True,
    )
