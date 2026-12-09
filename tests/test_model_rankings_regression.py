"""Frozen Round 21 regression tests for historical ranking preparation.

These tests preserve the original production ranking contract,
including the historical treatment of tied qualifying ranks.

Local numerical benchmarks are optional for public installations.
"""

import hashlib

import numpy as np
import pandas as pd
import pytest

from pantheon.config import ProjectPaths

from pantheon.features.builder import (
    FeatureTables,
    FEATURE_TABLE_NAMES,
)

from pantheon.model.indexing import (
    build_state_index,
    attach_model_indices,
)

from pantheon.model.rankings import pack_rankings


# ==========================================================
# Benchmark configuration
# ==========================================================


ROOT = (
    ProjectPaths.discover().benchmarks_dir
    / "v2.2-live-r21"
    / "deterministic_inputs"
)

if not ROOT.is_dir():

    pytest.skip(
        "Local Round 21 deterministic benchmarks unavailable.",
        allow_module_level=True,
    )


KEYS = (
    "dy",
    "csy",
    "tenure",
    "valid",
    "choice",
    "candidate_mask",
    "raceId",
    "year",
    "n_races",
    "max_field",
)

ARRAY_KEYS = KEYS[:-2]

EXPECTED_DTYPES = {
    "dy": np.int64,
    "csy": np.int64,
    "tenure": np.float64,
    "valid": np.bool_,
    "choice": np.bool_,
    "candidate_mask": np.bool_,
    "raceId": np.int64,
    "year": np.int64,
}

DEFERRED_COLUMNS = {
    "pace_contrast": ["dy_a", "dy_b", "csy"],
    "pace_level": ["dy_a", "dy_b", "csy"],
    "q_contrast": ["dy_a", "dy_b", "csy"],
    "q1_level": ["dy_a", "dy_b", "csy"],
    "hist_quali": ["dy", "csy"],
    "hist_race": ["dy", "csy"],
}

SPECIFICATIONS = {
    "hist_q_pack": {
        "table": "hist_quali",
        "n_races": 224,
        "max_field": 28,
        "min_field": 14,
        "valid": 5726,
        "choice": 5502,
        "padding": 546,
        "candidate_true": 406,
        "candidate_cells": 175616,
        "tied_rows": 34,
        "tied_groups": 16,
        "cells": 32594,
    },
    "hist_race_pack": {
        "table": "hist_race",
        "n_races": 205,
        "max_field": 20,
        "min_field": 8,
        "valid": 2490,
        "choice": 2285,
        "padding": 1610,
        "candidate_true": 210,
        "candidate_cells": 82000,
        "tied_rows": 0,
        "tied_groups": 0,
        "cells": 21312,
    },
}


# ==========================================================
# Independent assertion helpers
# ==========================================================


def directory_hashes(root):

    return {
        str(path.relative_to(root)):
            hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def assert_exact_frame(actual, expected):

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
        check_like=False,
    )


def assert_exact_pack(actual, expected):

    assert tuple(actual) == KEYS

    assert tuple(expected) == KEYS

    for key in KEYS:

        a = np.asarray(actual[key])

        b = np.asarray(expected[key])

        assert a.dtype == b.dtype

        assert a.shape == b.shape

        np.testing.assert_array_equal(a, b)

        if key in ARRAY_KEYS:

            assert isinstance(actual[key], np.ndarray)

        else:

            assert type(actual[key]) is int


# ==========================================================
# Protected benchmark fixtures
# ==========================================================


@pytest.fixture(scope="module", autouse=True)
def protect_benchmarks():

    before = directory_hashes(ROOT)

    assert len(before) == 34

    yield

    assert directory_hashes(ROOT) == before


@pytest.fixture(scope="module")
def reference_features():

    return {
        name: pd.read_pickle(
            ROOT / "features" / f"{name}.pkl"
        )
        for name in FEATURE_TABLE_NAMES
    }


@pytest.fixture(scope="module")
def features(reference_features):

    tables = {}

    for name, reference in reference_features.items():

        deferred = DEFERRED_COLUMNS.get(name, [])

        if deferred:

            tables[name] = reference.drop(
                columns=deferred
            )

        else:

            tables[name] = reference.copy(deep=True)

    result = FeatureTables(**tables)

    before = {
        name: table.copy(deep=True)
        for name, table in result.as_dict().items()
    }

    yield result

    for name, expected in before.items():

        assert_exact_frame(
            result.as_dict()[name],
            expected,
        )


@pytest.fixture(scope="module")
def idx(features):

    result = build_state_index(features)

    before = {
        name: getattr(result, name).copy()
        for name in (
            "active_driver_years",
            "dy_map",
            "unique_drivers",
            "d_map",
            "dy_to_driver",
            "active_constructor_years",
            "csy_map",
        )
    }

    yield result

    for name, expected in before.items():

        actual = getattr(result, name)

        if isinstance(expected, np.ndarray):

            np.testing.assert_array_equal(
                actual,
                expected,
            )

        else:

            assert actual == expected


@pytest.fixture(scope="module")
def indexed(features, idx):

    result = attach_model_indices(
        features,
        idx,
    )

    before = {
        name: table.copy(deep=True)
        for name, table in result.as_dict().items()
    }

    yield result

    for name, expected in before.items():

        assert_exact_frame(
            result.as_dict()[name],
            expected,
        )


@pytest.fixture(scope="module")
def reference_packs():

    result = {}

    for name in SPECIFICATIONS:

        with np.load(
            ROOT / "rankings" / f"{name}.npz",
            allow_pickle=False,
        ) as loaded:

            result[name] = {
                key: loaded[key].copy()
                for key in loaded.files
            }

    return result


@pytest.fixture(scope="module")
def production_packs(indexed):

    return {
        name: pack_rankings(
            indexed.historical_rankings[spec["table"]]
        )
        for name, spec in SPECIFICATIONS.items()
    }


@pytest.fixture(
    scope="module",
    params=tuple(SPECIFICATIONS),
)
def ranking(
    request,
    indexed,
    production_packs,
    reference_packs,
):

    name = request.param

    spec = SPECIFICATIONS[name]

    return {
        "name": name,
        "spec": spec,
        "table": indexed.historical_rankings[spec["table"]],
        "packed": production_packs[name],
        "reference": reference_packs[name],
    }


# ==========================================================
# State and observation indexing integration
# ==========================================================


def test_production_state_counts(idx):

    assert idx.n_drivers == 259

    assert idx.n_driver_years == 1244

    assert idx.n_constructor_years == 555

    assert idx.n_driver_transitions == 985


def test_frozen_driver_state_order(idx):

    reference = pd.read_csv(
        ROOT / "index" / "driver_states.csv"
    )

    assert idx.active_driver_years == list(
        zip(
            reference["driver"],
            reference["year"],
        )
    )


def test_frozen_constructor_state_order(idx):

    reference = pd.read_csv(
        ROOT / "index" / "constructor_states.csv"
    )

    assert idx.active_constructor_years == list(
        zip(
            reference["constructorId"],
            reference["year"],
        )
    )


def test_frozen_driver_baseline_mapping(idx):

    expected = np.load(
        ROOT / "index" / "dy_to_driver.npy",
        allow_pickle=False,
    )

    assert idx.dy_to_driver.dtype == expected.dtype

    np.testing.assert_array_equal(
        idx.dy_to_driver,
        expected,
    )


@pytest.mark.parametrize(
    "name",
    tuple(DEFERRED_COLUMNS),
)
def test_indexed_observation_equivalence(
    name,
    indexed,
    reference_features,
):

    assert_exact_frame(
        indexed.as_dict()[name],
        reference_features[name],
    )


def test_total_indexed_observation_cells(indexed):

    assert sum(
        table.size
        for table in indexed.as_dict().values()
    ) == 441994


# ==========================================================
# Exact frozen ranking equivalence
# ==========================================================


def test_dictionary_contract(ranking):

    packed = ranking["packed"]

    assert isinstance(packed, dict)

    assert tuple(packed) == KEYS

    assert tuple(ranking["reference"]) == KEYS


def test_complete_frozen_pack_equivalence(ranking):

    assert_exact_pack(
        ranking["packed"],
        ranking["reference"],
    )


@pytest.mark.parametrize(
    "key",
    KEYS,
)
def test_individual_frozen_array_equivalence(
    key,
    ranking,
):

    actual = np.asarray(
        ranking["packed"][key]
    )

    expected = ranking["reference"][key]

    assert actual.dtype == expected.dtype

    assert actual.shape == expected.shape

    np.testing.assert_array_equal(
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "key",
    ARRAY_KEYS,
)
def test_array_data_types(key, ranking):

    actual = ranking["packed"][key]

    assert isinstance(actual, np.ndarray)

    assert actual.dtype == EXPECTED_DTYPES[key]


@pytest.mark.parametrize(
    "key",
    ("n_races", "max_field"),
)
def test_scalar_metadata(key, ranking):

    actual = ranking["packed"][key]

    assert type(actual) is int

    assert actual == ranking["spec"][key]


@pytest.mark.parametrize(
    "key",
    ("dy", "csy", "tenure", "valid", "choice"),
)
def test_rectangular_array_dimensions(key, ranking):

    spec = ranking["spec"]

    assert ranking["packed"][key].shape == (
        spec["n_races"],
        spec["max_field"],
    )


def test_candidate_mask_dimensions(ranking):

    M = ranking["spec"]["max_field"]

    assert ranking["packed"]["candidate_mask"].shape == (
        M,
        M,
    )


@pytest.mark.parametrize(
    "key",
    ("raceId", "year"),
)
def test_metadata_array_dimensions(key, ranking):

    assert ranking["packed"][key].shape == (
        ranking["spec"]["n_races"],
    )


def test_frozen_pack_cell_count(ranking):

    assert sum(
        np.asarray(value).size
        for value in ranking["packed"].values()
    ) == ranking["spec"]["cells"]


def test_total_frozen_pack_cells(production_packs):

    assert sum(
        np.asarray(value).size
        for packed in production_packs.values()
        for value in packed.values()
    ) == 53906


# ==========================================================
# Independent structural validation
# ==========================================================


def test_valid_observation_count(ranking):

    assert int(
        ranking["packed"]["valid"].sum()
    ) == ranking["spec"]["valid"]


def test_informative_choice_count(ranking):

    assert int(
        ranking["packed"]["choice"].sum()
    ) == ranking["spec"]["choice"]


def test_padding_count(ranking):

    assert int(
        (~ranking["packed"]["valid"]).sum()
    ) == ranking["spec"]["padding"]


def test_field_size_bounds(ranking):

    field_sizes = ranking["packed"]["valid"].sum(
        axis=1
    )

    assert field_sizes.min() == ranking["spec"]["min_field"]

    assert field_sizes.max() == ranking["spec"]["max_field"]


def test_valid_mask_prefix_structure(ranking):

    packed = ranking["packed"]

    field_sizes = packed["valid"].sum(axis=1)

    positions = np.arange(packed["max_field"])

    expected = (
        positions[None, :]
        < field_sizes[:, None]
    )

    np.testing.assert_array_equal(
        packed["valid"],
        expected,
    )


def test_choice_mask_prefix_structure(ranking):

    packed = ranking["packed"]

    field_sizes = packed["valid"].sum(axis=1)

    positions = np.arange(packed["max_field"])

    expected = (
        positions[None, :]
        < (field_sizes - 1)[:, None]
    )

    np.testing.assert_array_equal(
        packed["choice"],
        expected,
    )


def test_choice_mask_is_subset_of_valid(ranking):

    packed = ranking["packed"]

    assert np.all(
        ~packed["choice"] | packed["valid"]
    )


def test_candidate_mask_upper_triangle(ranking):

    packed = ranking["packed"]

    positions = np.arange(packed["max_field"])

    expected = (
        positions[None, :]
        >= positions[:, None]
    )

    np.testing.assert_array_equal(
        packed["candidate_mask"],
        expected,
    )


def test_candidate_mask_true_count(ranking):

    assert int(
        ranking["packed"]["candidate_mask"].sum()
    ) == ranking["spec"]["candidate_true"]


def test_sequential_candidate_availability(ranking):

    packed = ranking["packed"]

    R = packed["n_races"]

    M = packed["max_field"]

    field_sizes = packed["valid"].sum(axis=1)

    allowed = (
        packed["candidate_mask"][None, :, :]
        & packed["valid"][:, None, :]
    )

    expected = np.zeros(
        (R, M, M),
        dtype=bool,
    )

    for i, n in enumerate(field_sizes):

        for k in range(int(n)):

            expected[i, k, k:n] = True

    np.testing.assert_array_equal(
        allowed,
        expected,
    )

    assert allowed.size == ranking["spec"]["candidate_cells"]


def test_sequential_candidate_counts(ranking):

    packed = ranking["packed"]

    field_sizes = packed["valid"].sum(axis=1)

    positions = np.arange(packed["max_field"])

    allowed = (
        packed["candidate_mask"][None, :, :]
        & packed["valid"][:, None, :]
    )

    expected = np.maximum(
        field_sizes[:, None] - positions[None, :],
        0,
    )

    np.testing.assert_array_equal(
        allowed.sum(axis=2),
        expected,
    )


def test_final_competitor_is_uninformative(ranking):

    packed = ranking["packed"]

    final = (
        packed["valid"] & ~packed["choice"]
    )

    allowed = (
        packed["candidate_mask"][None, :, :]
        & packed["valid"][:, None, :]
    )

    counts = allowed.sum(axis=2)

    assert int(final.sum()) == packed["n_races"]

    assert np.all(counts[final] == 1)

    assert np.all(counts[packed["choice"]] >= 2)

    assert np.all(counts[~packed["valid"]] == 0)


def test_observed_competitor_is_available(ranking):

    packed = ranking["packed"]

    positions = np.arange(packed["max_field"])

    allowed = (
        packed["candidate_mask"][None, :, :]
        & packed["valid"][:, None, :]
    )

    np.testing.assert_array_equal(
        allowed[:, positions, positions],
        packed["valid"],
    )


@pytest.mark.parametrize(
    "key",
    ("dy", "csy", "tenure"),
)
def test_padding_values_are_zero(key, ranking):

    packed = ranking["packed"]

    assert np.all(
        packed[key][~packed["valid"]] == 0
    )


def test_driver_state_bounds(ranking, idx):

    packed = ranking["packed"]

    states = packed["dy"][packed["valid"]]

    assert np.all(states >= 0)

    assert np.all(states < idx.n_driver_years)


def test_constructor_state_bounds(ranking, idx):

    packed = ranking["packed"]

    states = packed["csy"][packed["valid"]]

    assert np.all(states >= 0)

    assert np.all(states < idx.n_constructor_years)


def test_familiarity_is_finite(ranking):

    assert np.isfinite(
        ranking["packed"]["tenure"]
    ).all()


# ==========================================================
# Historical row reconstruction
# ==========================================================


def test_race_ordering(ranking):

    expected = np.asarray(
        sorted(ranking["table"]["raceId"].unique()),
        dtype=np.int64,
    )

    np.testing.assert_array_equal(
        ranking["packed"]["raceId"],
        expected,
    )


def test_year_metadata(ranking):

    packed = ranking["packed"]

    table = ranking["table"]

    expected = (
        table.groupby("raceId", sort=True)["year"]
        .first()
        .to_numpy(dtype=np.int64)
    )

    np.testing.assert_array_equal(
        packed["year"],
        expected,
    )


@pytest.mark.parametrize(
    "key,column",
    [
        ("dy", "dy"),
        ("csy", "csy"),
        ("tenure", "tenure_c"),
    ],
)
def test_recover_original_ranking_rows(
    key,
    column,
    ranking,
):

    packed = ranking["packed"]

    table = ranking["table"]

    recovered = 0

    for i, (race_id, group) in enumerate(
        table.groupby("raceId", sort=True)
    ):

        ordered = group.sort_values("rank_value")

        assert packed["raceId"][i] == race_id

        valid = packed["valid"][i]

        np.testing.assert_array_equal(
            packed[key][i, valid],
            ordered[column].to_numpy(),
        )

        recovered += int(valid.sum())

    assert recovered == len(table)


def test_reverse_driver_state_mapping(ranking, idx):

    packed = ranking["packed"]

    table = ranking["table"]

    checked = 0

    for i, (_, group) in enumerate(
        table.groupby("raceId", sort=True)
    ):

        ordered = group.sort_values("rank_value")

        actual = [
            idx.active_driver_years[int(state)]
            for state in packed["dy"][i, packed["valid"][i]]
        ]

        expected = list(
            zip(
                ordered["driver"],
                ordered["year"].astype(int),
            )
        )

        assert actual == expected

        checked += len(actual)

    assert checked == len(table)


def test_reverse_constructor_state_mapping(ranking, idx):

    packed = ranking["packed"]

    table = ranking["table"]

    checked = 0

    for i, (_, group) in enumerate(
        table.groupby("raceId", sort=True)
    ):

        ordered = group.sort_values("rank_value")

        actual = [
            idx.active_constructor_years[int(state)]
            for state in packed["csy"][i, packed["valid"][i]]
        ]

        expected = list(
            zip(
                ordered["constructorId"].astype(int),
                ordered["year"].astype(int),
            )
        )

        assert actual == expected

        checked += len(actual)

    assert checked == len(table)


# ==========================================================
# Historical tied-rank compatibility
# ==========================================================


def test_tied_rank_observation_count(ranking):

    tied = ranking["table"].duplicated(
        ["raceId", "rank_value"],
        keep=False,
    )

    assert int(tied.sum()) == ranking["spec"]["tied_rows"]


def test_tied_rank_group_count(ranking):

    table = ranking["table"]

    tied = table.duplicated(
        ["raceId", "rank_value"],
        keep=False,
    )

    assert (
        table.loc[tied, "raceId"].nunique()
        == ranking["spec"]["tied_groups"]
    )


@pytest.mark.parametrize(
    "key",
    ("dy", "csy", "tenure"),
)
def test_original_tied_rank_ordering(key, ranking):

    table = ranking["table"]

    packed = ranking["packed"]

    reference = ranking["reference"]

    tied = table.duplicated(
        ["raceId", "rank_value"],
        keep=False,
    )

    race_ids = table.loc[tied, "raceId"].unique()

    assert len(race_ids) == ranking["spec"]["tied_groups"]

    for race_id in race_ids:

        i = int(
            np.flatnonzero(
                packed["raceId"] == race_id
            )[0]
        )

        valid = packed["valid"][i]

        np.testing.assert_array_equal(
            packed[key][i, valid],
            reference[key][i, valid],
        )


# ==========================================================
# Determinism and memory independence
# ==========================================================


def test_repeated_packing_is_exact(ranking):

    repeated = pack_rankings(ranking["table"])

    assert repeated is not ranking["packed"]

    assert_exact_pack(
        repeated,
        ranking["packed"],
    )


@pytest.mark.parametrize(
    "key",
    ARRAY_KEYS,
)
def test_independent_array_allocation(key, ranking):

    repeated = pack_rankings(ranking["table"])

    original = ranking["packed"][key]

    assert repeated[key] is not original

    assert not np.shares_memory(
        repeated[key],
        original,
    )


@pytest.mark.parametrize(
    "key",
    ARRAY_KEYS,
)
def test_output_mutation_isolation(key, ranking):

    repeated = pack_rankings(ranking["table"])

    if repeated[key].dtype == np.bool_:

        repeated[key][:] = ~repeated[key]

    else:

        repeated[key][:] = -999

    assert_exact_pack(
        ranking["packed"],
        ranking["reference"],
    )

    assert_exact_pack(
        pack_rankings(ranking["table"]),
        ranking["reference"],
    )


def test_input_memory_independence(ranking):

    packed = ranking["packed"]

    table = ranking["table"]

    for key, column in (
        ("dy", "dy"),
        ("csy", "csy"),
        ("tenure", "tenure_c"),
        ("raceId", "raceId"),
        ("year", "year"),
    ):

        assert not np.shares_memory(
            packed[key],
            table[column].to_numpy(),
        )


def test_input_dataframe_protection(ranking):

    table = ranking["table"]

    before = table.copy(deep=True)

    pack_rankings(table)

    assert_exact_frame(
        table,
        before,
    )


# ==========================================================
# Combined historical ranking contract
# ==========================================================


def test_combined_historical_ranking_counts(production_packs):

    groups = sum(
        packed["n_races"]
        for packed in production_packs.values()
    )

    valid = sum(
        int(packed["valid"].sum())
        for packed in production_packs.values()
    )

    choices = sum(
        int(packed["choice"].sum())
        for packed in production_packs.values()
    )

    padding = sum(
        int((~packed["valid"]).sum())
        for packed in production_packs.values()
    )

    assert groups == 429

    assert valid == 8216

    assert choices == 7787

    assert padding == 2156

    assert choices == valid - groups


def test_combined_candidate_availability_cells(
    production_packs,
):

    cells = 0

    for packed in production_packs.values():

        allowed = (
            packed["candidate_mask"][None, :, :]
            & packed["valid"][:, None, :]
        )

        cells += allowed.size

    assert cells == 257616


def test_combined_state_mapping_count(production_packs):

    mappings = sum(
        2 * int(packed["valid"].sum())
        for packed in production_packs.values()
    )

    assert mappings == 16432
