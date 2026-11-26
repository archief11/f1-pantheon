"""Mathematical unit tests for model centring operators."""

import numpy as np
import pytest

from pantheon.model.operators import (
    weighted_centering_matrix,
)


ATOL = 1e-12


def assert_close(actual, expected):

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=ATOL,
    )


def uniform_projection(n):

    return (
        np.eye(n, dtype=np.float64)
        - np.full((n, n), 1.0 / n)
    )


@pytest.fixture
def single_year_keys():

    return [
        ("alpha", 2023),
        ("bravo", 2023),
        ("charlie", 2023),
    ]


@pytest.fixture
def multi_season():

    keys = [
        ("alpha", 2023),
        ("alpha", 2024),
        ("bravo", 2023),
        ("bravo", 2024),
        ("charlie", 2023),
        ("delta", 2025),
        ("echo", 2025),
        ("foxtrot", 2025),
        ("golf", 2026),
    ]

    weights = np.array(
        [1.0, 2.0, 3.0, 2.0, 4.0, 0.0, 2.0, 5.0, 1.0],
        dtype=np.float64,
    )

    years = np.array(
        [year for _, year in keys],
        dtype=int,
    )

    P = weighted_centering_matrix(
        keys,
        weights,
    )

    return keys, weights, years, P


# ==========================================================
# Basic construction
# ==========================================================


def test_projection_type(multi_season):

    _, _, _, P = multi_season

    assert isinstance(P, np.ndarray)


def test_projection_shape(multi_season):

    _, _, _, P = multi_season

    assert P.shape == (9, 9)


def test_projection_dtype(multi_season):

    _, _, _, P = multi_season

    assert P.dtype == np.float64


def test_projection_finite(multi_season):

    _, _, _, P = multi_season

    assert np.isfinite(P).all()


def test_exact_interleaved_projection():

    keys = [
        ("alpha", 2023),
        ("alpha", 2024),
        ("bravo", 2023),
        ("bravo", 2024),
        ("charlie", 2023),
    ]

    weights = np.array(
        [1.0, 2.0, 3.0, 2.0, 4.0]
    )

    expected = np.array(
        [
            [0.875, 0.0, -0.375, 0.0, -0.5],
            [0.0, 0.5, 0.0, -0.5, 0.0],
            [-0.125, 0.0, 0.625, 0.0, -0.5],
            [0.0, -0.5, 0.0, 0.5, 0.0],
            [-0.125, 0.0, -0.375, 0.0, 0.5],
        ],
        dtype=np.float64,
    )

    actual = weighted_centering_matrix(
        keys,
        weights,
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_exact_latent_transformation():

    keys = [
        ("alpha", 2023),
        ("alpha", 2024),
        ("bravo", 2023),
        ("bravo", 2024),
        ("charlie", 2023),
    ]

    weights = np.array(
        [1.0, 2.0, 3.0, 2.0, 4.0]
    )

    x = np.array(
        [2.0, 4.0, 6.0, 8.0, 10.0]
    )

    expected = np.array(
        [-5.5, -2.0, -1.5, 2.0, 2.5]
    )

    P = weighted_centering_matrix(
        keys,
        weights,
    )

    np.testing.assert_array_equal(
        P @ x,
        expected,
    )


# ==========================================================
# Mathematical projection properties
# ==========================================================


def test_idempotence(multi_season):

    _, _, _, P = multi_season

    assert_close(P @ P, P)


@pytest.mark.parametrize(
    "year",
    [2023, 2024, 2025, 2026],
)
def test_weighted_left_null_space(
    multi_season,
    year,
):

    _, weights, years, P = multi_season

    w = np.where(
        years == year,
        weights,
        0.0,
    )

    assert_close(
        w @ P,
        np.zeros(len(years)),
    )


@pytest.mark.parametrize(
    "year",
    [2023, 2024, 2025, 2026],
)
def test_seasonal_right_null_space(
    multi_season,
    year,
):

    _, _, years, P = multi_season

    indicator = (
        years == year
    ).astype(np.float64)

    assert_close(
        P @ indicator,
        np.zeros(len(years)),
    )


def test_independent_null_vectors(multi_season):

    _, _, years, P = multi_season

    basis = np.column_stack(
        [
            (years == year).astype(np.float64)
            for year in np.unique(years)
        ]
    )

    assert np.linalg.matrix_rank(basis) == 4

    assert_close(
        P @ basis,
        np.zeros_like(basis),
    )


def test_global_projection_rank(multi_season):

    _, _, _, P = multi_season

    assert np.linalg.matrix_rank(P) == 5


def test_global_projection_nullity(multi_season):

    _, _, _, P = multi_season

    assert P.shape[0] - np.linalg.matrix_rank(P) == 4


def test_projection_trace(multi_season):

    _, _, _, P = multi_season

    assert_close(
        np.trace(P),
        5.0,
    )


@pytest.mark.parametrize(
    "year, expected_rank",
    [
        (2023, 2),
        (2024, 1),
        (2025, 2),
        (2026, 0),
    ],
)
def test_seasonal_block_rank(
    multi_season,
    year,
    expected_rank,
):

    _, _, years, P = multi_season

    ids = np.where(
        years == year
    )[0]

    block = P[np.ix_(ids, ids)]

    assert np.linalg.matrix_rank(
        block
    ) == expected_rank


def test_cross_season_isolation(multi_season):

    _, _, years, P = multi_season

    mask = (
        years[:, None] != years[None, :]
    )

    assert mask.sum() == 58

    np.testing.assert_array_equal(
        P[mask],
        np.zeros(mask.sum()),
    )


def test_uniform_weight_symmetry(single_year_keys):

    P = weighted_centering_matrix(
        single_year_keys,
        np.array([2.0, 2.0, 2.0]),
    )

    np.testing.assert_array_equal(
        P,
        P.T,
    )


def test_unequal_weight_asymmetry(single_year_keys):

    P = weighted_centering_matrix(
        single_year_keys,
        np.array([1.0, 3.0, 4.0]),
    )

    assert not np.allclose(P, P.T)

    assert np.max(
        np.abs(P - P.T)
    ) == 0.375


# ==========================================================
# Latent performance transformations
# ==========================================================


@pytest.mark.parametrize("seed", range(20))
def test_independent_mean_subtraction(
    multi_season,
    seed,
):

    _, weights, years, P = multi_season

    rng = np.random.default_rng(seed)

    x = rng.normal(size=len(years))

    expected = x.copy()

    for year in np.unique(years):

        ids = np.where(years == year)[0]

        expected[ids] -= np.average(
            x[ids],
            weights=weights[ids],
        )

    assert_close(
        P @ x,
        expected,
    )


@pytest.mark.parametrize("seed", range(20))
def test_weighted_mean_after_projection(
    multi_season,
    seed,
):

    _, weights, years, P = multi_season

    rng = np.random.default_rng(seed)

    x = rng.normal(size=len(years))

    centred = P @ x

    for year in np.unique(years):

        ids = np.where(years == year)[0]

        assert_close(
            np.average(
                centred[ids],
                weights=weights[ids],
            ),
            0.0,
        )


@pytest.mark.parametrize("seed", range(20))
def test_repeated_projection(
    multi_season,
    seed,
):

    _, _, years, P = multi_season

    rng = np.random.default_rng(seed)

    x = rng.normal(size=len(years))

    centred = P @ x

    assert_close(
        P @ centred,
        centred,
    )


@pytest.mark.parametrize("seed", range(20))
def test_seasonal_shift_invariance(
    multi_season,
    seed,
):

    _, _, years, P = multi_season

    rng = np.random.default_rng(seed)

    x = rng.normal(size=len(years))

    shift = np.zeros_like(x)

    for year in np.unique(years):

        shift[years == year] = rng.normal()

    assert_close(
        P @ (x + shift),
        P @ x,
    )


@pytest.mark.parametrize("seed", range(20))
def test_within_season_differences(
    multi_season,
    seed,
):

    _, _, years, P = multi_season

    rng = np.random.default_rng(seed)

    x = rng.normal(size=len(years))

    centred = P @ x

    for year in np.unique(years):

        ids = np.where(years == year)[0]

        original = x[ids]

        transformed = centred[ids]

        assert_close(
            transformed[:, None] - transformed[None, :],
            original[:, None] - original[None, :],
        )


# ==========================================================
# Original fallback semantics
# ==========================================================


@pytest.mark.parametrize(
    "values",
    [
        [0.0, 0.0, 0.0],
        [-1.0, -2.0, 1.0],
        [-2.0, 1.0, 1.0],
        [1.0, np.nan, 2.0],
        [1.0, np.inf, 2.0],
        [1.0, -np.inf, 2.0],
        [np.inf, -np.inf, 1.0],
        [np.nan, np.nan, np.nan],
    ],
    ids=[
        "all-zero",
        "negative-total",
        "zero-total",
        "nan",
        "positive-infinity",
        "negative-infinity",
        "mixed-infinities",
        "all-nan",
    ],
)
def test_uniform_fallback(
    single_year_keys,
    values,
):

    weights = np.array(
        values,
        dtype=np.float64,
    )

    before = weights.copy()

    P = weighted_centering_matrix(
        single_year_keys,
        weights,
    )

    assert np.isfinite(P).all()

    np.testing.assert_array_equal(
        P,
        uniform_projection(3),
    )

    np.testing.assert_array_equal(
        weights,
        before,
    )

    assert_close(P @ P, P)


@pytest.mark.parametrize(
    "values",
    [
        [0.0, 2.0, 2.0],
        [0.0, 4.0, 0.0],
        [-1.0, 2.0, 3.0],
    ],
    ids=[
        "some-zero",
        "single-positive",
        "signed-positive-total",
    ],
)
def test_original_positive_total_semantics(
    single_year_keys,
    values,
):

    weights = np.array(
        values,
        dtype=np.float64,
    )

    expected = (
        np.eye(3)
        - np.tile(
            weights / weights.sum(),
            (3, 1),
        )
    )

    actual = weighted_centering_matrix(
        single_year_keys,
        weights,
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )

    assert_close(
        weights @ actual,
        np.zeros(3),
    )

    assert_close(
        actual @ actual,
        actual,
    )

    assert np.linalg.matrix_rank(actual) == 2


def test_fallback_isolation_between_seasons():

    keys = [
        ("alpha", 2023),
        ("alpha", 2024),
        ("bravo", 2023),
        ("bravo", 2024),
        ("charlie", 2023),
    ]

    weights = np.array(
        [1.0, np.nan, 3.0, 2.0, 4.0]
    )

    expected = np.array(
        [
            [0.875, 0.0, -0.375, 0.0, -0.5],
            [0.0, 0.5, 0.0, -0.5, 0.0],
            [-0.125, 0.0, 0.625, 0.0, -0.5],
            [0.0, -0.5, 0.0, 0.5, 0.0],
            [-0.125, 0.0, -0.375, 0.0, 0.5],
        ],
        dtype=np.float64,
    )

    actual = weighted_centering_matrix(
        keys,
        weights,
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


# ==========================================================
# Invariance properties
# ==========================================================


@pytest.mark.parametrize(
    "scale",
    [0.125, 0.5, 2.0, 8.0, 100.0],
)
def test_positive_weight_scaling(
    multi_season,
    scale,
):

    keys, weights, _, P = multi_season

    actual = weighted_centering_matrix(
        keys,
        weights * scale,
    )

    assert_close(actual, P)


@pytest.mark.parametrize("seed", range(20))
def test_permutation_equivariance(
    multi_season,
    seed,
):

    keys, weights, _, P = multi_season

    rng = np.random.default_rng(seed)

    permutation = rng.permutation(
        len(keys)
    )

    actual = weighted_centering_matrix(
        [keys[i] for i in permutation],
        weights[permutation],
    )

    expected = P[
        np.ix_(
            permutation,
            permutation,
        )
    ]

    assert_close(actual, expected)


# ==========================================================
# Boundary conditions and input types
# ==========================================================


@pytest.mark.parametrize(
    "value",
    [
        1.0,
        0.0,
        -1.0,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_single_state_projection(value):

    actual = weighted_centering_matrix(
        [("alpha", 2023)],
        np.array([value]),
    )

    np.testing.assert_array_equal(
        actual,
        np.zeros((1, 1)),
    )


def test_empty_state_population():

    actual = weighted_centering_matrix(
        [],
        np.array([], dtype=np.float64),
    )

    assert actual.shape == (0, 0)
    assert actual.dtype == np.float64


@pytest.mark.parametrize(
    "dtype",
    [
        np.int32,
        np.int64,
        np.float32,
        np.float64,
    ],
)
def test_weight_dtype_conversion(
    single_year_keys,
    dtype,
):

    weights = np.array(
        [1, 3, 4],
        dtype=dtype,
    )

    before = weights.copy()

    actual = weighted_centering_matrix(
        single_year_keys,
        weights,
    )

    expected = weighted_centering_matrix(
        single_year_keys,
        weights.astype(np.float64),
    )

    assert actual.dtype == np.float64

    np.testing.assert_array_equal(
        actual,
        expected,
    )

    np.testing.assert_array_equal(
        weights,
        before,
    )


def test_constructor_identifiers(single_year_keys):

    constructor_keys = [
        (10, 2023),
        (20, 2023),
        (30, 2023),
    ]

    weights = np.array(
        [1.0, 3.0, 4.0]
    )

    actual = weighted_centering_matrix(
        constructor_keys,
        weights,
    )

    expected = weighted_centering_matrix(
        single_year_keys,
        weights,
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_nonconsecutive_seasons():

    keys = [
        ("alpha", 1982),
        ("bravo", 2026),
        ("charlie", 1982),
        ("delta", 2026),
    ]

    weights = np.ones(4)

    expected = np.array(
        [
            [0.5, 0.0, -0.5, 0.0],
            [0.0, 0.5, 0.0, -0.5],
            [-0.5, 0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0, 0.5],
        ]
    )

    actual = weighted_centering_matrix(
        keys,
        weights,
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


# ==========================================================
# Determinism and input protection
# ==========================================================


def test_state_keys_unchanged(multi_season):

    keys, weights, _, _ = multi_season

    before = keys.copy()

    weighted_centering_matrix(
        keys,
        weights,
    )

    assert keys == before


def test_observation_weights_unchanged(multi_season):

    keys, weights, _, _ = multi_season

    before = weights.copy()

    weighted_centering_matrix(
        keys,
        weights,
    )

    np.testing.assert_array_equal(
        weights,
        before,
    )


def test_deterministic_reconstruction(multi_season):

    keys, weights, _, P = multi_season

    repeated = weighted_centering_matrix(
        keys,
        weights,
    )

    np.testing.assert_array_equal(
        repeated,
        P,
    )


def test_independent_matrix_allocation(multi_season):

    keys, weights, _, P = multi_season

    repeated = weighted_centering_matrix(
        keys,
        weights,
    )

    assert repeated is not P

    assert not np.shares_memory(
        repeated,
        P,
    )

    repeated[0, 0] = 999.0

    assert P[0, 0] != 999.0
