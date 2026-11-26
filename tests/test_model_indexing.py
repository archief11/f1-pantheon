"""Synthetic regression tests for joint model state indexing."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pantheon.features.builder import FeatureTables

from pantheon.model.indexing import (
    StateIndex,
    CenteringWeights,
    IndexedObservations,
    build_state_index,
    build_centering_weights,
    index_modern_observations,
    index_historical_observations,
    attach_model_indices,
)


MODERN_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)

HISTORICAL_NAMES = (
    "hist_quali",
    "hist_race",
)


@pytest.fixture
def features():

    modern = pd.DataFrame(
        {
            "driver_a": ["bravo", "alpha", "alpha"],
            "driver_b": ["alpha", "charlie", "bravo"],
            "constructorId": [10, 2, 10],
            "year": [2023, 2025, 2023],
            "y": [0.5, -0.2, 0.1],
            "weight": [1.0, 0.5, 1.0],
        },
        index=[7, 2, 7],
    )

    historical = pd.DataFrame(
        {
            "driver": ["delta", "alpha"],
            "constructorId": [30, 30],
            "year": [1990, 1990],
            "rank_value": [1, 2],
        },
        index=[4, 9],
    )

    pace = pd.DataFrame(
        {
            "driver": [
                "alpha",
                "bravo",
                "alpha",
                "charlie",
                "outside",
                "alpha",
                "outside",
            ],
            "constructorId": [
                10, 10, 2, 2, 10, 999, 999
            ],
            "year": [
                2023, 2023, 2025, 2025,
                2023, 2023, 2023
            ],
            "pace_weight": [
                1.5, 2.0, 3.0, 4.0,
                100.0, 200.0, 300.0
            ],
        }
    )

    quali = pd.DataFrame(
        {
            "driver": [
                "alpha",
                "alpha",
                "bravo",
                "charlie",
            ],
            "constructorId": [10, 10, 10, 2],
            "year": [2023, 2023, 2023, 2025],
            "quali_weight": [0.5, 0.5, 1.0, 1.0],
        }
    )

    return FeatureTables(
        driver_event_cov=pd.DataFrame(),
        df_pace=pace,
        df_quali=quali,
        pace_contrast=modern.copy(),
        pace_level=modern.copy(),
        q_contrast=modern.copy(),
        q1_level=modern.copy(),
        hist_quali=historical.copy(),
        hist_race=historical.copy(),
    )


@pytest.fixture
def idx(features):

    return build_state_index(features)


# ==========================================================
# State populations
# ==========================================================


def test_state_index_type(idx):

    assert isinstance(idx, StateIndex)


def test_driver_year_population(idx):

    assert idx.active_driver_years == [
        ("alpha", 1990),
        ("alpha", 2023),
        ("alpha", 2025),
        ("bravo", 2023),
        ("charlie", 2025),
        ("delta", 1990),
    ]


def test_constructor_year_population(idx):

    assert idx.active_constructor_years == [
        (2, 2025),
        (10, 2023),
        (30, 1990),
    ]


def test_unique_driver_population(idx):

    assert idx.unique_drivers == [
        "alpha",
        "bravo",
        "charlie",
        "delta",
    ]


def test_driver_year_mapping(idx):

    assert idx.dy_map == {
        ("alpha", 1990): 0,
        ("alpha", 2023): 1,
        ("alpha", 2025): 2,
        ("bravo", 2023): 3,
        ("charlie", 2025): 4,
        ("delta", 1990): 5,
    }


def test_constructor_year_mapping(idx):

    assert idx.csy_map == {
        (2, 2025): 0,
        (10, 2023): 1,
        (30, 1990): 2,
    }


def test_unique_driver_mapping(idx):

    assert idx.d_map == {
        "alpha": 0,
        "bravo": 1,
        "charlie": 2,
        "delta": 3,
    }


def test_driver_mapping_array(idx):

    np.testing.assert_array_equal(
        idx.dy_to_driver,
        np.array(
            [0, 0, 0, 1, 2, 3],
            dtype=np.int64,
        ),
    )

    assert idx.dy_to_driver.dtype == np.int64


def test_dynamic_state_dimensions(idx):

    assert idx.n_drivers == 4
    assert idx.n_driver_years == 6
    assert idx.n_constructor_years == 3
    assert idx.n_driver_transitions == 2


def test_missing_seasons_not_inserted(idx):

    assert ("alpha", 2024) not in idx.dy_map


def test_individual_observations_do_not_create_states(idx):

    assert "outside" not in idx.d_map

    assert (999, 2023) not in idx.csy_map


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_each_modern_table_contributes_states(
    features,
    name,
):

    addition = pd.DataFrame(
        {
            "driver_a": ["extra_a"],
            "driver_b": ["extra_b"],
            "constructorId": [88],
            "year": [2026],
            "y": [0.0],
            "weight": [1.0],
        }
    )

    updated = replace(
        features,
        **{
            name: pd.concat(
                [getattr(features, name), addition]
            )
        },
    )

    idx = build_state_index(updated)

    assert ("extra_a", 2026) in idx.dy_map
    assert ("extra_b", 2026) in idx.dy_map
    assert (88, 2026) in idx.csy_map


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_each_historical_table_contributes_states(
    features,
    name,
):

    addition = pd.DataFrame(
        {
            "driver": ["extra_historical"],
            "constructorId": [89],
            "year": [1985],
            "rank_value": [1],
        }
    )

    updated = replace(
        features,
        **{
            name: pd.concat(
                [getattr(features, name), addition]
            )
        },
    )

    idx = build_state_index(updated)

    assert ("extra_historical", 1985) in idx.dy_map
    assert (89, 1985) in idx.csy_map


def test_state_index_row_permutation_invariance(
    features,
    idx,
):

    shuffled = FeatureTables(
        **{
            name: df.sample(
                frac=1.0,
                random_state=42,
            )
            for name, df in features.as_dict().items()
        }
    )

    actual = build_state_index(shuffled)

    assert actual.dy_map == idx.dy_map
    assert actual.csy_map == idx.csy_map
    assert actual.d_map == idx.d_map

    np.testing.assert_array_equal(
        actual.dy_to_driver,
        idx.dy_to_driver,
    )


def test_empty_likelihood_state_population(features):

    empty = replace(
        features,
        **{
            name: getattr(features, name).iloc[:0].copy()
            for name in MODERN_NAMES + HISTORICAL_NAMES
        },
    )

    idx = build_state_index(empty)

    assert idx.n_drivers == 0
    assert idx.n_driver_years == 0
    assert idx.n_constructor_years == 0
    assert idx.n_driver_transitions == 0

    assert idx.dy_map == {}
    assert idx.csy_map == {}
    assert idx.d_map == {}

    assert idx.dy_to_driver.shape == (0,)
    assert idx.dy_to_driver.dtype == np.int64


# ==========================================================
# Centring weights
# ==========================================================


def test_centering_weight_type(features, idx):

    weights = build_centering_weights(features, idx)

    assert isinstance(weights, CenteringWeights)


def test_driver_centering_weights(features, idx):

    weights = build_centering_weights(features, idx)

    np.testing.assert_array_equal(
        weights.dy_weight,
        np.array(
            [2.0, 2.5, 3.0, 3.0, 5.0, 2.0],
            dtype=np.float64,
        ),
    )


def test_constructor_centering_weights(features, idx):

    weights = build_centering_weights(features, idx)

    np.testing.assert_array_equal(
        weights.csy_weight,
        np.array(
            [8.0, 5.5, 4.0],
            dtype=np.float64,
        ),
    )


def test_centering_weight_dimensions(features, idx):

    weights = build_centering_weights(features, idx)

    assert weights.dy_weight.shape == (6,)
    assert weights.csy_weight.shape == (3,)

    assert weights.dy_weight.dtype == np.float64
    assert weights.csy_weight.dtype == np.float64


def test_global_weight_conservation(features, idx):

    weights = build_centering_weights(features, idx)

    assert weights.dy_weight.sum() == 17.5
    assert weights.csy_weight.sum() == 17.5


@pytest.mark.parametrize(
    "year, expected",
    [
        (1990, 4.0),
        (2023, 5.5),
        (2025, 8.0),
    ],
)
def test_seasonal_weight_conservation(
    features,
    idx,
    year,
    expected,
):

    weights = build_centering_weights(features, idx)

    dy_ids = [
        i
        for i, (_, y) in enumerate(
            idx.active_driver_years
        )
        if y == year
    ]

    csy_ids = [
        i
        for i, (_, y) in enumerate(
            idx.active_constructor_years
        )
        if y == year
    ]

    assert weights.dy_weight[dy_ids].sum() == expected

    assert weights.csy_weight[csy_ids].sum() == expected


@pytest.mark.parametrize(
    "driver, constructor",
    [
        ("outside", 10),
        ("alpha", 999),
        ("outside", 999),
    ],
)
def test_joint_exclusion_of_missing_states(
    features,
    idx,
    driver,
    constructor,
):

    baseline = build_centering_weights(features, idx)

    addition = pd.DataFrame(
        {
            "driver": [driver],
            "constructorId": [constructor],
            "year": [2023],
            "pace_weight": [10000.0],
        }
    )

    updated = replace(
        features,
        df_pace=pd.concat(
            [features.df_pace, addition],
            ignore_index=True,
        ),
    )

    actual = build_centering_weights(updated, idx)

    np.testing.assert_array_equal(
        actual.dy_weight,
        baseline.dy_weight,
    )

    np.testing.assert_array_equal(
        actual.csy_weight,
        baseline.csy_weight,
    )


def test_pair_weights_do_not_affect_centering(
    features,
    idx,
):

    baseline = build_centering_weights(features, idx)

    updated = replace(
        features,
        **{
            name: getattr(features, name).assign(
                weight=10000.0
            )
            for name in MODERN_NAMES
        },
    )

    actual = build_centering_weights(updated, idx)

    np.testing.assert_array_equal(
        actual.dy_weight,
        baseline.dy_weight,
    )

    np.testing.assert_array_equal(
        actual.csy_weight,
        baseline.csy_weight,
    )


def test_zero_weight_states_preserved(features, idx):

    updated = replace(
        features,
        df_pace=features.df_pace.iloc[:0].copy(),
        df_quali=features.df_quali.iloc[:0].copy(),
    )

    weights = build_centering_weights(updated, idx)

    np.testing.assert_array_equal(
        weights.dy_weight,
        [2.0, 0.0, 0.0, 0.0, 0.0, 2.0],
    )

    np.testing.assert_array_equal(
        weights.csy_weight,
        [0.0, 0.0, 4.0],
    )


def test_centering_weight_repeat_construction(
    features,
    idx,
):

    first = build_centering_weights(features, idx)

    second = build_centering_weights(features, idx)

    np.testing.assert_array_equal(
        first.dy_weight,
        second.dy_weight,
    )

    np.testing.assert_array_equal(
        first.csy_weight,
        second.csy_weight,
    )

    assert first.dy_weight is not second.dy_weight
    assert first.csy_weight is not second.csy_weight


# ==========================================================
# Observation reindexing
# ==========================================================


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_observation_indices(
    features,
    idx,
    name,
):

    actual = index_modern_observations(
        getattr(features, name),
        idx,
    )

    np.testing.assert_array_equal(
        actual["dy_a"],
        [3, 2, 1],
    )

    np.testing.assert_array_equal(
        actual["dy_b"],
        [1, 4, 3],
    )

    np.testing.assert_array_equal(
        actual["csy"],
        [1, 0, 1],
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_historical_observation_indices(
    features,
    idx,
    name,
):

    actual = index_historical_observations(
        getattr(features, name),
        idx,
    )

    np.testing.assert_array_equal(
        actual["dy"],
        [5, 0],
    )

    np.testing.assert_array_equal(
        actual["csy"],
        [2, 2],
    )


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
def test_original_observation_columns_preserved(
    features,
    idx,
    name,
):

    original = getattr(features, name)

    actual = attach_model_indices(
        features,
        idx,
    ).as_dict()[name]

    pd.testing.assert_frame_equal(
        actual[original.columns],
        original,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
    )

    assert actual is not original


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_index_column_order_and_dtype(
    features,
    idx,
    name,
):

    original = getattr(features, name)

    actual = index_modern_observations(
        original,
        idx,
    )

    assert list(actual.columns) == (
        list(original.columns)
        + ["dy_a", "dy_b", "csy"]
    )

    for column in ("dy_a", "dy_b", "csy"):

        assert actual[column].dtype == np.int64


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_historical_index_column_order_and_dtype(
    features,
    idx,
    name,
):

    original = getattr(features, name)

    actual = index_historical_observations(
        original,
        idx,
    )

    assert list(actual.columns) == (
        list(original.columns)
        + ["dy", "csy"]
    )

    for column in ("dy", "csy"):

        assert actual[column].dtype == np.int64


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_duplicate_dataframe_indices_preserved(
    features,
    idx,
    name,
):

    actual = index_modern_observations(
        getattr(features, name),
        idx,
    )

    assert actual.index.tolist() == [7, 2, 7]


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
def test_empty_observation_schema(
    features,
    idx,
    name,
):

    original = getattr(
        features,
        name,
    ).iloc[:0].copy()

    if name in MODERN_NAMES:

        actual = index_modern_observations(
            original,
            idx,
        )

        columns = ["dy_a", "dy_b", "csy"]

    else:

        actual = index_historical_observations(
            original,
            idx,
        )

        columns = ["dy", "csy"]

    assert actual.empty

    assert list(actual.columns) == (
        list(original.columns) + columns
    )

    for column in columns:

        assert actual[column].dtype == np.int64


@pytest.mark.parametrize(
    "column",
    ["dy_a", "dy_b", "csy"],
)
def test_existing_modern_index_rejected(
    features,
    idx,
    column,
):

    invalid = features.pace_contrast.assign(
        **{column: 0}
    )

    with pytest.raises(
        ValueError,
        match="already contain model indices",
    ):

        index_modern_observations(invalid, idx)


@pytest.mark.parametrize("column", ["dy", "csy"])
def test_existing_historical_index_rejected(
    features,
    idx,
    column,
):

    invalid = features.hist_quali.assign(
        **{column: 0}
    )

    with pytest.raises(
        ValueError,
        match="already contain model indices",
    ):

        index_historical_observations(invalid, idx)


@pytest.mark.parametrize(
    "column, value",
    [
        ("driver_a", "unknown"),
        ("driver_b", "unknown"),
        ("constructorId", 999),
        ("year", 1900),
    ],
)
def test_unknown_modern_state_rejected(
    features,
    idx,
    column,
    value,
):

    invalid = features.pace_contrast.assign(
        **{column: value}
    )

    with pytest.raises(KeyError):

        index_modern_observations(invalid, idx)


@pytest.mark.parametrize(
    "column, value",
    [
        ("driver", "unknown"),
        ("constructorId", 999),
        ("year", 1900),
    ],
)
def test_unknown_historical_state_rejected(
    features,
    idx,
    column,
    value,
):

    invalid = features.hist_quali.assign(
        **{column: value}
    )

    with pytest.raises(KeyError):

        index_historical_observations(invalid, idx)


# ==========================================================
# Complete indexing interface
# ==========================================================


def test_indexed_observations_container(
    features,
    idx,
):

    actual = attach_model_indices(features, idx)

    assert isinstance(actual, IndexedObservations)

    assert tuple(actual.modern_observations) == (
        MODERN_NAMES
    )

    assert tuple(actual.historical_rankings) == (
        HISTORICAL_NAMES
    )

    assert tuple(actual.as_dict()) == (
        MODERN_NAMES + HISTORICAL_NAMES
    )


def test_dynamic_observation_counts(features, idx):

    actual = attach_model_indices(features, idx)

    assert actual.n_modern_observations == 12
    assert actual.n_historical_rankings == 4
    assert actual.n_likelihood_input_rows == 16


def test_dictionary_interfaces_are_independent(
    features,
    idx,
):

    actual = attach_model_indices(features, idx)

    tables = actual.as_dict()

    tables.clear()

    assert len(actual.as_dict()) == 6


def test_indexed_tables_are_independent(
    features,
    idx,
):

    first = attach_model_indices(features, idx)

    second = attach_model_indices(features, idx)

    for name in MODERN_NAMES + HISTORICAL_NAMES:

        a = getattr(first, name)
        b = getattr(second, name)

        assert a is not b

        pd.testing.assert_frame_equal(
            a,
            b,
            check_exact=True,
            check_dtype=True,
        )


def test_indexed_table_mutation_does_not_change_features(
    features,
    idx,
):

    before = features.pace_contrast.copy(deep=True)

    indexed = attach_model_indices(features, idx)

    indexed.pace_contrast.iloc[0, 0] = "modified"

    pd.testing.assert_frame_equal(
        features.pace_contrast,
        before,
        check_exact=True,
    )


def test_complete_indexing_preserves_features(features):

    before = {
        name: df.copy(deep=True)
        for name, df in features.as_dict().items()
    }

    idx = build_state_index(features)

    build_centering_weights(features, idx)

    attach_model_indices(features, idx)

    for name, expected in before.items():

        pd.testing.assert_frame_equal(
            features.as_dict()[name],
            expected,
            check_exact=True,
            check_dtype=True,
            check_index_type=True,
        )


def test_downstream_indexing_preserves_state_index(
    features,
    idx,
):

    before = {
        "active_driver_years":
            idx.active_driver_years.copy(),
        "active_constructor_years":
            idx.active_constructor_years.copy(),
        "unique_drivers":
            idx.unique_drivers.copy(),
        "dy_map": idx.dy_map.copy(),
        "csy_map": idx.csy_map.copy(),
        "d_map": idx.d_map.copy(),
        "dy_to_driver": idx.dy_to_driver.copy(),
    }

    build_centering_weights(features, idx)

    attach_model_indices(features, idx)

    for name, expected in before.items():

        actual = getattr(idx, name)

        if isinstance(expected, np.ndarray):

            np.testing.assert_array_equal(
                actual,
                expected,
            )

        else:

            assert actual == expected
