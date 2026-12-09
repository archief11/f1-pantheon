"""Synthetic tests for historical ranking preparation.

These tests require no frozen benchmarks, network access,
symbolic model construction or posterior sampling.
"""

import numpy as np
import pandas as pd
import pytest

from pantheon.model.rankings import pack_rankings


COLUMNS = [
    "raceId",
    "year",
    "rank_value",
    "dy",
    "csy",
    "tenure_c",
]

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

FIXED_POPULATIONS = [
    pytest.param([2], id="minimum-field"),
    pytest.param([28], id="single-large-field"),
    pytest.param([4, 4, 4], id="equal-fields"),
    pytest.param([2, 3, 4, 5, 6], id="increasing"),
    pytest.param([6, 5, 4, 3, 2], id="decreasing"),
    pytest.param([2, 8, 28, 14, 3], id="mixed"),
    pytest.param([14, 20, 26, 28], id="historical"),
    pytest.param([1, 4, 1, 2, 1], id="singletons-mixed"),
    pytest.param([1, 2, 3], id="singleton-first"),
    pytest.param([2, 3, 1], id="singleton-last"),
    pytest.param([64, 2, 16], id="large-field"),
    pytest.param([2] * 50, id="many-small-fields"),
]


# ==========================================================
# Independent reference helpers
# ==========================================================


def make_population(field_sizes, seed=42):

    rng = np.random.default_rng(seed)

    rows = []

    next_driver = 0

    for i, n in enumerate(field_sizes):

        race_id = 100 + 7 * i

        year = 1982 + i % 14

        ranks = np.cumsum(
            rng.integers(1, 4, size=n)
        )

        for j in range(n):

            rows.append({
                "raceId": race_id,
                "year": year,
                "rank_value": int(ranks[j]),
                "dy": next_driver,
                "csy": next_driver // 2,
                "tenure_c": float(rng.normal()),
            })

            next_driver += 1

    df = pd.DataFrame(
        rows,
        columns=COLUMNS,
    )

    if len(df):

        df = df.sample(
            frac=1.0,
            random_state=seed,
        )

        df.index = (
            np.arange(len(df)) * 3 + 10
        )

    return df


def independent_pack(df):
    """Reference implementation for unique observed ranks."""

    records = df.to_dict("records")

    race_ids = sorted({
        int(row["raceId"])
        for row in records
    })

    groups = []

    for race_id in race_ids:

        rows = [
            row
            for row in records
            if row["raceId"] == race_id
        ]

        if len(rows) < 2:

            continue

        ranks = [
            row["rank_value"]
            for row in rows
        ]

        assert len(ranks) == len(set(ranks))

        groups.append(
            sorted(
                rows,
                key=lambda row: row["rank_value"],
            )
        )

    if not groups:

        raise ValueError(
            "No historical ranking groups supplied."
        )

    R = len(groups)

    M = max(map(len, groups))

    def padded(column, dtype):

        return np.asarray(
            [
                [row[column] for row in rows]
                + [0] * (M - len(rows))
                for rows in groups
            ],
            dtype=dtype,
        )

    return {
        "dy": padded("dy", np.int64),
        "csy": padded("csy", np.int64),
        "tenure": padded("tenure_c", np.float64),
        "valid": np.asarray(
            [
                [j < len(rows) for j in range(M)]
                for rows in groups
            ],
            dtype=bool,
        ),
        "choice": np.asarray(
            [
                [j < len(rows) - 1 for j in range(M)]
                for rows in groups
            ],
            dtype=bool,
        ),
        "candidate_mask": np.asarray(
            [
                [j >= k for j in range(M)]
                for k in range(M)
            ],
            dtype=bool,
        ),
        "raceId": np.asarray(
            [rows[0]["raceId"] for rows in groups],
            dtype=np.int64,
        ),
        "year": np.asarray(
            [rows[0]["year"] for rows in groups],
            dtype=np.int64,
        ),
        "n_races": R,
        "max_field": M,
    }


def assert_exact_pack(actual, expected):

    assert tuple(actual) == KEYS

    assert tuple(expected) == KEYS

    for key in ARRAY_KEYS:

        assert isinstance(actual[key], np.ndarray)

        assert actual[key].dtype == expected[key].dtype

        assert actual[key].shape == expected[key].shape

        np.testing.assert_array_equal(
            actual[key],
            expected[key],
        )

    for key in ("n_races", "max_field"):

        assert type(actual[key]) is int

        assert actual[key] == expected[key]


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


def assert_mask_contract(packed):

    R = packed["n_races"]

    M = packed["max_field"]

    valid = packed["valid"]

    choice = packed["choice"]

    candidate = packed["candidate_mask"]

    assert valid.shape == (R, M)

    assert choice.shape == (R, M)

    assert candidate.shape == (M, M)

    field_sizes = valid.sum(axis=1)

    positions = np.arange(M)

    assert np.all(field_sizes >= 2)

    assert field_sizes.max() == M

    np.testing.assert_array_equal(
        valid,
        positions[None, :] < field_sizes[:, None],
    )

    np.testing.assert_array_equal(
        choice,
        positions[None, :] < (field_sizes - 1)[:, None],
    )

    np.testing.assert_array_equal(
        candidate,
        positions[None, :] >= positions[:, None],
    )

    assert np.all(~choice | valid)

    allowed = (
        candidate[None, :, :]
        & valid[:, None, :]
    )

    counts = allowed.sum(axis=2)

    expected_counts = np.maximum(
        field_sizes[:, None] - positions[None, :],
        0,
    )

    np.testing.assert_array_equal(
        counts,
        expected_counts,
    )

    assert np.all(counts[choice] >= 2)

    final = valid & ~choice

    assert int(final.sum()) == R

    assert np.all(counts[final] == 1)

    assert np.all(counts[~valid] == 0)

    np.testing.assert_array_equal(
        allowed[:, positions, positions],
        valid,
    )

    assert int(choice.sum()) == int(valid.sum()) - R

    for key in ("dy", "csy", "tenure"):

        assert np.all(packed[key][~valid] == 0)


# ==========================================================
# Fixtures
# ==========================================================


@pytest.fixture
def small_population():

    return pd.DataFrame(
        [
            [200, 1983, 2, 4, 3, -0.25],
            [100, 1982, 3, 2, 1, -0.25],
            [200, 1983, 1, 3, 2, 0.25],
            [100, 1982, 1, 0, 0, 0.5],
            [100, 1982, 2, 1, 0, -0.25],
        ],
        columns=COLUMNS,
    )


@pytest.fixture
def mixed_population():

    return make_population(
        [2, 14, 20, 28, 1, 5],
        seed=42,
    )


# ==========================================================
# Explicit analytical examples
# ==========================================================


def test_dictionary_contract(small_population):

    packed = pack_rankings(small_population)

    assert isinstance(packed, dict)

    assert tuple(packed) == KEYS

    assert packed["n_races"] == 2

    assert packed["max_field"] == 3

    assert type(packed["n_races"]) is int

    assert type(packed["max_field"]) is int


def test_explicit_driver_indices(small_population):

    packed = pack_rankings(small_population)

    np.testing.assert_array_equal(
        packed["dy"],
        [[0, 1, 2], [3, 4, 0]],
    )


def test_explicit_constructor_indices(small_population):

    packed = pack_rankings(small_population)

    np.testing.assert_array_equal(
        packed["csy"],
        [[0, 0, 1], [2, 3, 0]],
    )


def test_explicit_familiarity(small_population):

    packed = pack_rankings(small_population)

    np.testing.assert_array_equal(
        packed["tenure"],
        [
            [0.5, -0.25, -0.25],
            [0.25, -0.25, 0.0],
        ],
    )


def test_explicit_valid_mask(small_population):

    packed = pack_rankings(small_population)

    np.testing.assert_array_equal(
        packed["valid"],
        [
            [True, True, True],
            [True, True, False],
        ],
    )


def test_explicit_choice_mask(small_population):

    packed = pack_rankings(small_population)

    np.testing.assert_array_equal(
        packed["choice"],
        [
            [True, True, False],
            [True, False, False],
        ],
    )


def test_explicit_candidate_mask(small_population):

    packed = pack_rankings(small_population)

    np.testing.assert_array_equal(
        packed["candidate_mask"],
        [
            [True, True, True],
            [False, True, True],
            [False, False, True],
        ],
    )


def test_explicit_metadata(small_population):

    packed = pack_rankings(small_population)

    np.testing.assert_array_equal(
        packed["raceId"],
        [100, 200],
    )

    np.testing.assert_array_equal(
        packed["year"],
        [1982, 1983],
    )


def test_explicit_candidate_counts(small_population):

    packed = pack_rankings(small_population)

    allowed = (
        packed["candidate_mask"][None, :, :]
        & packed["valid"][:, None, :]
    )

    np.testing.assert_array_equal(
        allowed.sum(axis=2),
        [
            [3, 2, 1],
            [2, 1, 0],
        ],
    )


# ==========================================================
# Fixed synthetic populations
# ==========================================================


@pytest.mark.parametrize(
    "field_sizes",
    FIXED_POPULATIONS,
)
def test_fixed_population_equivalence(field_sizes):

    df = make_population(field_sizes)

    assert_exact_pack(
        pack_rankings(df),
        independent_pack(df),
    )


@pytest.mark.parametrize(
    "field_sizes",
    FIXED_POPULATIONS,
)
def test_fixed_population_masks(field_sizes):

    packed = pack_rankings(
        make_population(field_sizes)
    )

    assert_mask_contract(packed)

    assert packed["n_races"] == sum(
        n >= 2 for n in field_sizes
    )

    assert int(packed["valid"].sum()) == sum(
        n for n in field_sizes if n >= 2
    )


@pytest.mark.parametrize(
    "field_sizes",
    FIXED_POPULATIONS,
)
def test_fixed_population_input_protection(field_sizes):

    df = make_population(field_sizes)

    before = df.copy(deep=True)

    pack_rankings(df)

    assert_exact_frame(df, before)


# ==========================================================
# Data types and metadata
# ==========================================================


@pytest.mark.parametrize(
    "key",
    ARRAY_KEYS,
)
def test_output_array_dtype(key, small_population):

    packed = pack_rankings(small_population)

    assert packed[key].dtype == EXPECTED_DTYPES[key]


@pytest.mark.parametrize(
    "integer_dtype",
    [np.int16, np.int32, np.int64],
)
@pytest.mark.parametrize(
    "float_dtype",
    [np.float32, np.float64],
)
def test_input_dtype_conversion(
    integer_dtype,
    float_dtype,
    small_population,
):

    df = small_population.copy(deep=True)

    for column in (
        "raceId",
        "year",
        "rank_value",
        "dy",
        "csy",
    ):

        df[column] = df[column].astype(integer_dtype)

    df["tenure_c"] = df["tenure_c"].astype(float_dtype)

    assert_exact_pack(
        pack_rankings(df),
        independent_pack(df),
    )


# ==========================================================
# Padding and singleton semantics
# ==========================================================


def test_legitimate_zero_indices_are_valid(small_population):

    packed = pack_rankings(small_population)

    assert packed["dy"][0, 0] == 0

    assert packed["csy"][0, 0] == 0

    assert packed["valid"][0, 0]

    assert packed["choice"][0, 0]

    assert packed["dy"][1, 2] == 0

    assert not packed["valid"][1, 2]

    assert not packed["choice"][1, 2]


def test_zero_familiarity_is_not_padding(small_population):

    df = small_population.copy(deep=True)

    df["tenure_c"] = 0.0

    packed = pack_rankings(df)

    assert np.all(packed["tenure"] == 0.0)

    assert int(packed["valid"].sum()) == len(df)

    assert int((~packed["valid"]).sum()) == 1


def test_singletons_do_not_enter_packed_groups():

    df = make_population([1, 3, 1, 2, 1])

    packed = pack_rankings(df)

    np.testing.assert_array_equal(
        packed["raceId"],
        [107, 121],
    )

    assert packed["n_races"] == 2

    assert packed["max_field"] == 3

    assert int(packed["valid"].sum()) == 5


@pytest.mark.parametrize(
    "field_sizes",
    [
        [],
        [1],
        [1, 1, 1],
        [1] * 50,
    ],
)
def test_no_informative_groups_raises(field_sizes):

    df = make_population(field_sizes)

    with pytest.raises(
        ValueError,
        match=r"^No historical ranking groups supplied\.$",
    ):

        pack_rankings(df)


# ==========================================================
# Ordinal ranking semantics
# ==========================================================


@pytest.mark.parametrize(
    "scale,offset",
    [
        (1, 0),
        (1, 100),
        (17, 100),
        (100, 1000),
        (3, -100),
    ],
)
def test_positive_affine_rank_invariance(
    scale,
    offset,
    mixed_population,
):

    df = mixed_population.copy(deep=True)

    reference = pack_rankings(df)

    df["rank_value"] = (
        scale * df["rank_value"] + offset
    )

    assert_exact_pack(
        pack_rankings(df),
        reference,
    )


def test_consecutive_rank_replacement(mixed_population):

    df = mixed_population.copy(deep=True)

    reference = pack_rankings(df)

    df["rank_value"] = (
        df.groupby("raceId")["rank_value"]
        .rank(method="first")
        .astype(int)
    )

    assert_exact_pack(
        pack_rankings(df),
        reference,
    )


@pytest.mark.parametrize(
    "seed",
    range(50),
)
def test_unique_rank_permutation_invariance(
    seed,
    mixed_population,
):

    reference = pack_rankings(mixed_population)

    permuted = mixed_population.sample(
        frac=1.0,
        random_state=seed,
    )

    assert_exact_pack(
        pack_rankings(permuted),
        reference,
    )


# ==========================================================
# Original tied-rank compatibility
# ==========================================================


@pytest.mark.parametrize(
    "seed",
    range(20),
)
def test_tied_rank_original_sorting_compatibility(seed):

    df = make_population(
        [5, 14, 28],
        seed=42,
    )

    df["rank_value"] = df["rank_value"] // 5

    assert df.duplicated(
        ["raceId", "rank_value"],
        keep=False,
    ).any()

    df = df.sample(
        frac=1.0,
        random_state=seed,
    )

    packed = pack_rankings(df)

    for i, (race_id, group) in enumerate(
        df.groupby("raceId", sort=True)
    ):

        expected = group.sort_values("rank_value")

        n = len(expected)

        assert packed["raceId"][i] == race_id

        for key, column in (
            ("dy", "dy"),
            ("csy", "csy"),
            ("tenure", "tenure_c"),
        ):

            np.testing.assert_array_equal(
                packed[key][i, :n],
                expected[column].to_numpy(),
            )

    assert_mask_contract(packed)


def test_all_tied_field_retains_all_observations():

    df = make_population([28])

    df["rank_value"] = 1

    packed = pack_rankings(df)

    expected = df.sort_values("rank_value")

    np.testing.assert_array_equal(
        packed["dy"][0],
        expected["dy"].to_numpy(),
    )

    assert int(packed["valid"].sum()) == 28

    assert int(packed["choice"].sum()) == 27


# ==========================================================
# Randomised independent equivalence
# ==========================================================


@pytest.mark.parametrize(
    "seed",
    range(100),
)
def test_random_population_equivalence(seed):

    rng = np.random.default_rng(2026 + seed)

    n_groups = int(
        rng.integers(1, 21)
    )

    sizes = rng.integers(
        1,
        33,
        size=n_groups,
    ).tolist()

    sizes[0] = max(sizes[0], 2)

    df = make_population(
        sizes,
        seed=1000 + seed,
    )

    before = df.copy(deep=True)

    packed = pack_rankings(df)

    assert_exact_pack(
        packed,
        independent_pack(df),
    )

    assert_mask_contract(packed)

    assert_exact_frame(df, before)


# ==========================================================
# Irrelevant columns and index labels
# ==========================================================


def test_additional_columns_ignored(mixed_population):

    df = mixed_population.copy(deep=True)

    reference = pack_rankings(df)

    df["unused_column"] = "irrelevant"

    assert_exact_pack(
        pack_rankings(df),
        reference,
    )


def test_column_order_invariance(mixed_population):

    df = mixed_population

    reordered = df[
        list(reversed(df.columns))
    ]

    assert_exact_pack(
        pack_rankings(reordered),
        pack_rankings(df),
    )


def test_duplicate_index_labels_ignored(mixed_population):

    df = mixed_population.copy(deep=True)

    reference = pack_rankings(df)

    df.index = ["duplicate"] * len(df)

    assert_exact_pack(
        pack_rankings(df),
        reference,
    )


# ==========================================================
# Determinism and memory independence
# ==========================================================


def test_repeated_packing_is_exact(mixed_population):

    first = pack_rankings(mixed_population)

    second = pack_rankings(mixed_population)

    assert_exact_pack(first, second)

    assert first is not second


@pytest.mark.parametrize(
    "key",
    ARRAY_KEYS,
)
def test_independent_array_allocation(
    key,
    mixed_population,
):

    first = pack_rankings(mixed_population)

    second = pack_rankings(mixed_population)

    assert first[key] is not second[key]

    assert not np.shares_memory(
        first[key],
        second[key],
    )


@pytest.mark.parametrize(
    "key",
    ARRAY_KEYS,
)
def test_output_mutation_isolation(
    key,
    mixed_population,
):

    df = mixed_population

    before = df.copy(deep=True)

    first = pack_rankings(df)

    second = pack_rankings(df)

    reference = independent_pack(df)

    if first[key].dtype == np.bool_:

        first[key][:] = ~first[key]

    else:

        first[key][:] = -999

    assert_exact_pack(second, reference)

    assert_exact_frame(df, before)

    assert_exact_pack(
        pack_rankings(df),
        reference,
    )


def test_packed_arrays_do_not_alias_input(mixed_population):

    df = mixed_population

    packed = pack_rankings(df)

    for key, column in (
        ("dy", "dy"),
        ("csy", "csy"),
        ("tenure", "tenure_c"),
        ("raceId", "raceId"),
        ("year", "year"),
    ):

        assert not np.shares_memory(
            packed[key],
            df[column].to_numpy(),
        )
