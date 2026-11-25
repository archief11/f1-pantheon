"""Frozen Round 21 regression tests for modern observations."""

from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pantheon.config import ProjectPaths

from pantheon.features.observations import (
    PAIR_COLUMNS,
    build_pair_and_level_data,
    build_pace_observations,
    build_qualifying_observations,
    build_modern_observations,
)


# ==========================================================
# Frozen benchmark configuration
# ==========================================================


PATHS = ProjectPaths.discover()

BENCHMARK = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
)

REFERENCE = (
    BENCHMARK
    / "deterministic_inputs"
    / "features"
)

INPUT_NAMES = (
    "df_pace",
    "df_quali",
)

MODERN_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)

REQUIRED_NAMES = INPUT_NAMES + MODERN_NAMES

INDEX_COLUMNS = [
    "dy_a",
    "dy_b",
    "csy",
]

EXPECTED_SHAPES = {
    "pace_contrast": (5258, 10),
    "pace_level": (5258, 10),
    "q_contrast": (9427, 11),
    "q1_level": (5159, 11),
}

EXPECTED_HISTORICAL = {
    "pace_contrast": 5054,
    "pace_level": 5054,
    "q_contrast": 8979,
    "q1_level": 4936,
}

EXPECTED_LIVE = {
    "pace_contrast": 204,
    "pace_level": 204,
    "q_contrast": 448,
    "q1_level": 223,
}

EXPECTED_LIVE_RACES = set(
    range(1169, 1190)
)

pytestmark = pytest.mark.skipif(
    not BENCHMARK.exists(),
    reason="Local Round 21 numerical benchmarks unavailable.",
)


# ==========================================================
# Fixtures and protection
# ==========================================================


def assert_exact(actual, expected):
    """Require exact DataFrame equivalence."""

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


@pytest.fixture(scope="module")
def benchmark_files():

    files = {
        name: REFERENCE / f"{name}.pkl"
        for name in REQUIRED_NAMES
    }

    missing = [
        str(path)
        for path in files.values()
        if not path.is_file()
    ]

    assert not missing, (
        "Incomplete local observation benchmarks: "
        + ", ".join(missing)
    )

    return files


@pytest.fixture(scope="module", autouse=True)
def protect_benchmarks_and_network(benchmark_files):

    before = {
        name: sha256(path.read_bytes()).hexdigest()
        for name, path in benchmark_files.items()
    }

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError(
            "Unexpected network request."
        ),
    ):

        yield

    after = {
        name: sha256(path.read_bytes()).hexdigest()
        for name, path in benchmark_files.items()
    }

    assert before == after


@pytest.fixture(scope="module")
def inputs(benchmark_files):

    return {
        name: pd.read_pickle(
            benchmark_files[name]
        )
        for name in INPUT_NAMES
    }


@pytest.fixture(scope="module")
def input_copies(inputs):

    return {
        name: table.copy(deep=True)
        for name, table in inputs.items()
    }


@pytest.fixture(scope="module")
def modern(inputs, input_copies):

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected frozen feature read during construction."
        ),
    ):

        result = build_modern_observations(
            inputs["df_pace"],
            inputs["df_quali"],
        )

    for name in INPUT_NAMES:

        assert_exact(
            inputs[name],
            input_copies[name],
        )

    return result


@pytest.fixture(scope="module")
def frozen(modern, benchmark_files):
    """Load comparison references after construction."""

    return {
        name: pd.read_pickle(
            benchmark_files[name]
        ).drop(
            columns=INDEX_COLUMNS
        )
        for name in MODERN_NAMES
    }


@pytest.fixture(scope="module")
def generic(inputs):

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected frozen feature read during construction."
        ),
    ):

        pc, pl = build_pair_and_level_data(
            inputs["df_pace"],
            y_col="y_pace",
            individual_weight_col="pace_weight",
        )

        qc, ql = build_pair_and_level_data(
            inputs["df_quali"],
            y_col="y_quali",
            individual_weight_col="quali_weight",
            session_col="session",
        )

    return {
        "pace_contrast": pc,
        "pace_level": pl,
        "q_contrast": qc,
        "q_level_all": ql,
    }


@pytest.fixture(scope="module")
def repeated(inputs, modern):

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected frozen feature read during construction."
        ),
    ):

        return build_modern_observations(
            inputs["df_pace"],
            inputs["df_quali"],
        )


# ==========================================================
# Exact production equivalence
# ==========================================================


def test_modern_table_names(modern):

    assert tuple(modern) == MODERN_NAMES


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_exact_frozen_equivalence(modern, frozen, name):

    assert_exact(
        modern[name],
        frozen[name],
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_expected_shape(modern, name):

    assert modern[name].shape == EXPECTED_SHAPES[name]


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_exact_column_order(modern, frozen, name):

    assert list(modern[name].columns) == list(
        frozen[name].columns
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_exact_column_dtypes(modern, frozen, name):

    pd.testing.assert_series_equal(
        modern[name].dtypes,
        frozen[name].dtypes,
        check_exact=True,
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_exact_index(modern, frozen, name):

    pd.testing.assert_index_equal(
        modern[name].index,
        frozen[name].index,
        exact=True,
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_zero_numerical_difference(modern, frozen, name):

    columns = modern[name].select_dtypes(
        include=[np.number]
    ).columns

    for column in columns:

        np.testing.assert_array_equal(
            modern[name][column].to_numpy(),
            frozen[name][column].to_numpy(),
        )


def test_total_modern_observation_rows(modern):

    assert sum(
        len(table)
        for table in modern.values()
    ) == 25102


def test_total_exact_feature_cells(modern, frozen):

    for name in MODERN_NAMES:

        assert_exact(
            modern[name],
            frozen[name],
        )

    assert sum(
        table.size
        for table in modern.values()
    ) == 265606


# ==========================================================
# Observation integrity
# ==========================================================


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_no_missing_values(modern, name):

    assert modern[name].notna().all().all()


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_no_nonfinite_numeric_values(modern, name):

    numeric = modern[name].select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_positive_weights(modern, name):

    assert modern[name]["weight"].gt(0.0).all()


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_driver_orientation(modern, name):

    df = modern[name]

    assert df["driverId_a"].lt(
        df["driverId_b"]
    ).all()


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_unique_observation_groups(modern, name):

    df = modern[name]

    keys = [
        "raceId",
        "year",
        "constructorId",
    ]

    if "session" in df.columns:

        keys.append("session")

    assert not df.duplicated(keys).any()


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_sorted_observation_groups(modern, name):

    df = modern[name]

    keys = [
        "raceId",
        "year",
        "constructorId",
    ]

    if "session" in df.columns:

        keys.append("session")

    assert_exact(
        df,
        df.sort_values(keys),
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_model_state_indices_absent(modern, name):

    assert set(INDEX_COLUMNS).isdisjoint(
        modern[name].columns
    )


# ==========================================================
# Historical and live coverage
# ==========================================================


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_historical_observation_counts(modern, name):

    assert int(
        modern[name]["year"].le(2025).sum()
    ) == EXPECTED_HISTORICAL[name]


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_live_observation_counts(modern, name):

    assert int(
        modern[name]["year"].eq(2026).sum()
    ) == EXPECTED_LIVE[name]


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_live_race_coverage(modern, name):

    df = modern[name]

    races = set(
        df.loc[
            df["year"].eq(2026),
            "raceId",
        ]
    )

    assert races == EXPECTED_LIVE_RACES


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_year_bounds(modern, name):

    assert modern[name]["year"].min() == 1996

    assert modern[name]["year"].max() == 2026


# ==========================================================
# Pace observation composition
# ==========================================================


@pytest.mark.parametrize(
    "name",
    [
        "pace_contrast",
        "pace_level",
    ],
)
def test_pace_matches_generic_builder(modern, generic, name):

    assert_exact(
        modern[name],
        generic[name],
    )


def test_pace_pair_metadata_alignment(modern):

    columns = list(PAIR_COLUMNS)

    assert_exact(
        modern["pace_contrast"][columns],
        modern["pace_level"][columns],
    )


def test_pace_contrast_and_level_weights_equal(modern):

    np.testing.assert_array_equal(
        modern["pace_contrast"]["weight"].to_numpy(),
        modern["pace_level"]["weight"].to_numpy(),
    )


# ==========================================================
# Independent harmonic weight verification
# ==========================================================


def individual_pair_weights(
    pairs,
    observations,
    weight_column,
    *,
    include_session=False,
):
    """Recover individual reliability weights independently."""

    keys = [
        "raceId",
        "year",
        "constructorId",
    ]

    if include_session:

        keys.append("session")

    source = observations[
        keys + [
            "driverId",
            weight_column,
        ]
    ]

    joined = pairs.merge(
        source.rename(
            columns={
                "driverId": "driverId_a",
                weight_column: "wa",
            }
        ),
        on=keys + ["driverId_a"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    joined = joined.merge(
        source.rename(
            columns={
                "driverId": "driverId_b",
                weight_column: "wb",
            }
        ),
        on=keys + ["driverId_b"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    assert len(joined) == len(pairs)

    assert joined[["wa", "wb"]].notna().all().all()

    return (
        joined["wa"].to_numpy(dtype=float),
        joined["wb"].to_numpy(dtype=float),
    )


@pytest.mark.parametrize(
    "name",
    [
        "pace_contrast",
        "pace_level",
    ],
)
def test_pace_harmonic_weights_independently(
    modern,
    inputs,
    name,
):

    pairs = modern[name]

    wa, wb = individual_pair_weights(
        pairs,
        inputs["df_pace"],
        "pace_weight",
    )

    expected = 2.0 / (
        1.0 / wa + 1.0 / wb
    )

    np.testing.assert_array_equal(
        pairs["weight"].to_numpy(),
        expected,
    )


@pytest.mark.parametrize(
    "name",
    [
        "q_contrast",
        "q_level_all",
    ],
)
def test_generic_qualifying_harmonic_weights(
    generic,
    inputs,
    name,
):

    pairs = generic[name]

    wa, wb = individual_pair_weights(
        pairs,
        inputs["df_quali"],
        "quali_weight",
        include_session=True,
    )

    expected = 2.0 / (
        1.0 / wa + 1.0 / wb
    )

    np.testing.assert_array_equal(
        pairs["weight"].to_numpy(),
        expected,
    )


# ==========================================================
# Qualifying contrast construction
# ==========================================================


def test_qualifying_contrast_session_counts(modern):

    counts = modern["q_contrast"][
        "session"
    ].value_counts()

    assert counts.to_dict() == {
        "q1": 5159,
        "q2": 2787,
        "q3": 1481,
    }


def test_qualifying_contrast_non_weight_equivalence(
    modern,
    generic,
):

    assert_exact(
        modern["q_contrast"].drop(
            columns="weight"
        ),
        generic["q_contrast"].drop(
            columns="weight"
        ),
    )


def test_qualifying_contrast_weight_override_count(
    modern,
    generic,
):

    changed = modern["q_contrast"]["weight"].ne(
        generic["q_contrast"]["weight"]
    )

    assert int(changed.sum()) == 2410


def test_qualifying_common_session_group_count(modern):

    groups = modern["q_contrast"].groupby(
        [
            "raceId",
            "constructorId",
        ]
    )

    assert groups.ngroups == 5159


def test_qualifying_common_session_distribution(modern):

    counts = modern["q_contrast"].groupby(
        [
            "raceId",
            "constructorId",
        ]
    ).size()

    assert counts.value_counts().to_dict() == {
        1: 2372,
        2: 1306,
        3: 1481,
    }


def test_qualifying_inverse_session_weights(modern):

    df = modern["q_contrast"]

    counts = df.groupby(
        [
            "raceId",
            "constructorId",
        ]
    )["session"].transform("count").astype(float)

    expected = 1.0 / counts

    np.testing.assert_array_equal(
        df["weight"].to_numpy(),
        expected.to_numpy(),
    )


def test_qualifying_unit_total_weights(modern):

    totals = modern["q_contrast"].groupby(
        [
            "raceId",
            "constructorId",
        ]
    )["weight"].sum()

    np.testing.assert_array_equal(
        totals.to_numpy(),
        np.ones(5159),
    )


@pytest.mark.parametrize(
    "weight,expected_count",
    [
        (1.0, 2372),
        (0.5, 2612),
        (1.0 / 3.0, 4443),
    ],
)
def test_qualifying_final_weight_distribution(
    modern,
    weight,
    expected_count,
):

    assert int(
        modern["q_contrast"]["weight"].eq(
            weight
        ).sum()
    ) == expected_count


# ==========================================================
# Q1 level construction
# ==========================================================


def test_q1_only_level_observations(modern):

    assert modern["q1_level"]["session"].eq(
        "q1"
    ).all()


def test_q1_level_unit_weights(modern):

    assert modern["q1_level"]["weight"].eq(
        1.0
    ).all()


def test_q1_level_non_weight_equivalence(modern, generic):

    all_levels = generic["q_level_all"]

    expected = all_levels.loc[
        all_levels["session"].eq("q1")
    ]

    assert_exact(
        modern["q1_level"].drop(
            columns="weight"
        ),
        expected.drop(
            columns="weight"
        ),
    )


def test_q1_level_weight_override_count(modern, generic):

    all_levels = generic["q_level_all"]

    q1 = all_levels.loc[
        all_levels["session"].eq("q1")
    ]

    changed = modern["q1_level"]["weight"].ne(
        q1["weight"]
    )

    assert int(changed.sum()) == 3667


def test_non_q1_level_removal_count(modern, generic):

    assert (
        len(generic["q_level_all"])
        - len(modern["q1_level"])
    ) == 4268


def test_q1_level_filtered_index_preserved(modern, generic):

    all_levels = generic["q_level_all"]

    expected_index = all_levels.loc[
        all_levels["session"].eq("q1")
    ].index

    pd.testing.assert_index_equal(
        modern["q1_level"].index,
        expected_index,
        exact=True,
    )


def test_q1_level_index_not_reset(modern):

    index = modern["q1_level"].index

    assert not isinstance(
        index,
        pd.RangeIndex,
    )

    assert index[:10].tolist() == [
        0, 1, 3, 5, 6, 7, 10, 13, 16, 17,
    ]

    assert index[-1] == 9426


def test_q1_level_matches_contrast_metadata(modern):

    contrast = modern["q_contrast"]

    columns = list(PAIR_COLUMNS) + ["session"]

    expected = contrast.loc[
        contrast["session"].eq("q1"),
        columns,
    ]

    assert_exact(
        modern["q1_level"][columns],
        expected,
    )


# ==========================================================
# Generic qualifying level integrity
# ==========================================================


def test_generic_qualifying_level_count(generic):

    assert generic["q_level_all"].shape == (
        9427,
        11,
    )


def test_generic_qualifying_level_session_counts(generic):

    counts = generic["q_level_all"][
        "session"
    ].value_counts()

    assert counts.to_dict() == {
        "q1": 5159,
        "q2": 2787,
        "q3": 1481,
    }


def test_generic_qualifying_pair_alignment(generic):

    columns = list(PAIR_COLUMNS) + ["session"]

    assert_exact(
        generic["q_contrast"][columns],
        generic["q_level_all"][columns],
    )


def test_generic_qualifying_weights_aligned(generic):

    np.testing.assert_array_equal(
        generic["q_contrast"]["weight"].to_numpy(),
        generic["q_level_all"]["weight"].to_numpy(),
    )


# ==========================================================
# Repeatability and input protection
# ==========================================================


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_exact_repeat_construction(modern, repeated, name):

    assert_exact(
        repeated[name],
        modern[name],
    )


@pytest.mark.parametrize("name", INPUT_NAMES)
def test_inputs_unchanged(
    inputs,
    input_copies,
    modern,
    generic,
    repeated,
    name,
):

    assert_exact(
        inputs[name],
        input_copies[name],
    )


def test_all_benchmark_files_present(benchmark_files):

    assert len(benchmark_files) == 6

    assert all(
        path.is_file()
        for path in benchmark_files.values()
    )
