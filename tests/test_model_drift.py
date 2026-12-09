'''Synthetic mathematical tests for gap-aware driver drift.'''

import numpy as np
import pytest

from pantheon.model.indexing import StateIndex

from pantheon.model.operators import (
    build_gap_aware_driver_drift_operator,
)


ATOL = 1e-12
PRODUCTION_RHO = 0.85

RHO_VALUES = [
    0.0,
    0.1,
    0.5,
    0.85,
    0.95,
    0.99,
    1.0,
]


# ==========================================================
# Synthetic inputs and independent mathematical references
# ==========================================================


def make_index(careers, state_order=None):
    '''Construct a consistent synthetic StateIndex.'''

    drivers = sorted(careers)

    states = [
        (driver, year)
        for driver in drivers
        for year in sorted(careers[driver])
    ]

    if state_order is not None:

        states = [
            states[int(i)]
            for i in state_order
        ]

    d_map = {
        driver: i
        for i, driver in enumerate(drivers)
    }

    return StateIndex(
        active_driver_years=states,
        dy_map={
            key: i
            for i, key in enumerate(states)
        },
        unique_drivers=drivers,
        d_map=d_map,
        dy_to_driver=np.asarray(
            [d_map[d] for d, _ in states],
            dtype=np.int64,
        ),
        active_constructor_years=[],
        csy_map={},
    )


def get_careers(idx):

    careers = {
        driver: []
        for driver in idx.unique_drivers
    }

    for driver, year in idx.active_driver_years:

        careers[driver].append(int(year))

    for years in careers.values():

        years.sort()

    return careers


def transition_keys(idx):

    careers = get_careers(idx)

    return [
        (driver, year)
        for driver in idx.unique_drivers
        for year in careers[driver][1:]
    ]


def innovation_scale(rho, gap):
    '''Independent geometric-sum reference.'''

    return np.sqrt(
        sum(
            rho ** (2 * k)
            for k in range(gap)
        )
    )


def closed_form_operator(idx, rho):

    careers = get_careers(idx)

    columns = transition_keys(idx)

    column_map = {
        key: i
        for i, key in enumerate(columns)
    }

    expected = np.zeros(
        (
            idx.n_driver_years,
            idx.n_driver_transitions,
        ),
        dtype=np.float64,
    )

    for driver in idx.unique_drivers:

        years = careers[driver]

        for j in range(1, len(years)):

            innovation_year = years[j]

            gap = (
                innovation_year
                - years[j - 1]
            )

            scale = innovation_scale(
                rho,
                gap,
            )

            column = column_map[
                (driver, innovation_year)
            ]

            for year in years[j:]:

                row = idx.dy_map[
                    (driver, year)
                ]

                expected[row, column] = (
                    scale
                    * rho ** (year - innovation_year)
                )

    return expected


def recursive_drift(idx, rho, scaled_innovations):

    careers = get_careers(idx)

    columns = transition_keys(idx)

    column_map = {
        key: i
        for i, key in enumerate(columns)
    }

    expected = np.zeros(
        idx.n_driver_years,
        dtype=np.float64,
    )

    for driver in idx.unique_drivers:

        years = careers[driver]

        previous = 0.0

        for j in range(1, len(years)):

            year = years[j]

            gap = year - years[j - 1]

            column = column_map[
                (driver, year)
            ]

            current = (
                rho ** gap * previous
                + innovation_scale(rho, gap)
                * scaled_innovations[column]
            )

            expected[
                idx.dy_map[(driver, year)]
            ] = current

            previous = current

    return expected


def analytical_covariance(idx, rho, sigma):

    careers = get_careers(idx)

    expected = np.zeros(
        (
            idx.n_driver_years,
            idx.n_driver_years,
        ),
        dtype=np.float64,
    )

    for driver, years in careers.items():

        initial_year = years[0]

        for year_i in years:

            i = idx.dy_map[
                (driver, year_i)
            ]

            for year_j in years:

                j = idx.dy_map[
                    (driver, year_j)
                ]

                elapsed = (
                    min(year_i, year_j)
                    - initial_year
                )

                variance = (
                    sigma ** 2
                    * sum(
                        rho ** (2 * k)
                        for k in range(elapsed)
                    )
                )

                expected[i, j] = (
                    rho ** abs(year_i - year_j)
                    * variance
                )

    return expected


def assert_close(actual, expected):

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=ATOL,
    )


# ==========================================================
# Shared synthetic populations
# ==========================================================


@pytest.fixture
def small_index():

    return make_index(
        {
            "alpha": [2020, 2021, 2024],
            "bravo": [2021, 2022, 2023],
            "charlie": [2025],
        }
    )


@pytest.fixture
def expanded_careers():

    return {
        "continuous": list(range(2000, 2027)),
        "interrupted": [1990, 1992, 1997, 2003, 2010],
        "long_gap": [1982, 2026],
        "mixed": [1998, 1999, 2002, 2003, 2009, 2015],
        "rookie": [2026],
        "short_career": [2018, 2019],
    }


@pytest.fixture
def expanded_index(expanded_careers):

    return make_index(expanded_careers)


# ==========================================================
# Basic matrix construction
# ==========================================================


def test_small_population_dimensions(small_index):

    L = build_gap_aware_driver_drift_operator(
        small_index,
        PRODUCTION_RHO,
    )

    assert isinstance(L, np.ndarray)
    assert L.shape == (7, 4)
    assert L.dtype == np.float64
    assert np.isfinite(L).all()
    assert np.count_nonzero(L) == 6


def test_small_population_analytical_matrix(small_index):

    rho = PRODUCTION_RHO

    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [
                rho ** 3,
                np.sqrt(1.0 + rho**2 + rho**4),
                0.0,
                0.0,
            ],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, rho, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    actual = build_gap_aware_driver_drift_operator(
        small_index,
        rho,
    )

    assert_close(actual, expected)


def test_small_population_transition_order(small_index):

    assert transition_keys(small_index) == [
        ("alpha", 2021),
        ("alpha", 2024),
        ("bravo", 2022),
        ("bravo", 2023),
    ]

    L = build_gap_aware_driver_drift_operator(
        small_index,
        PRODUCTION_RHO,
    )

    for column, key in enumerate(
        transition_keys(small_index)
    ):

        row = small_index.dy_map[key]

        assert L[row, column] > 0.0

        assert np.all(
            L[row, column + 1:] == 0.0
        )


# ==========================================================
# Closed-form equivalence and autoregressive sensitivity
# ==========================================================


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_closed_form_coefficients(expanded_index, rho):

    actual = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    expected = closed_form_operator(
        expanded_index,
        rho,
    )

    assert actual.shape == (43, 37)

    assert_close(actual, expected)


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_structural_nonzero_pattern(expanded_index, rho):

    actual = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    expected = closed_form_operator(
        expanded_index,
        rho,
    )

    np.testing.assert_array_equal(
        actual != 0.0,
        expected != 0.0,
    )


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_full_column_rank(expanded_index, rho):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    assert np.linalg.matrix_rank(L) == 37

    assert (
        L.shape[0]
        - np.linalg.matrix_rank(L)
        == 6
    )


# ==========================================================
# Initialisation, isolation and temporal causality
# ==========================================================


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_first_season_initialisation(expanded_index, rho):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    careers = get_careers(expanded_index)

    initial_rows = [
        expanded_index.dy_map[(driver, years[0])]
        for driver, years in careers.items()
    ]

    np.testing.assert_array_equal(
        L[initial_rows, :],
        np.zeros((6, 37)),
    )


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_cross_driver_isolation(expanded_index, rho):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    columns = transition_keys(expanded_index)

    for row, (driver, _) in enumerate(
        expanded_index.active_driver_years
    ):

        for column, (other, _) in enumerate(columns):

            if driver != other:

                assert L[row, column] == 0.0


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_temporal_causality(expanded_index, rho):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    columns = transition_keys(expanded_index)

    for row, (driver, year) in enumerate(
        expanded_index.active_driver_years
    ):

        for column, (other, innovation_year) in enumerate(
            columns
        ):

            if driver == other and year < innovation_year:

                assert L[row, column] == 0.0


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_positive_innovation_diagonal(expanded_index, rho):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    rows = [
        expanded_index.dy_map[key]
        for key in transition_keys(expanded_index)
    ]

    block = L[rows, :]

    assert np.all(
        np.diag(block) > 0.0
    )

    np.testing.assert_array_equal(
        np.triu(block, k=1),
        np.zeros_like(block),
    )


# ==========================================================
# Independent recursive transformations
# ==========================================================


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("rho", RHO_VALUES)
def test_recursive_transform(expanded_index, rho, seed):

    rng = np.random.default_rng(seed)

    z = rng.normal(
        size=expanded_index.n_driver_transitions
    )

    sigma = rng.uniform(
        0.01,
        2.0,
    )

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    actual = L @ (sigma * z)

    expected = recursive_drift(
        expanded_index,
        rho,
        sigma * z,
    )

    assert_close(actual, expected)


# ==========================================================
# Analytical prior covariance
# ==========================================================


@pytest.mark.parametrize("rho", RHO_VALUES)
@pytest.mark.parametrize("sigma", [0.1, 0.25, 1.0])
def test_analytical_covariance(expanded_index, rho, sigma):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    actual = sigma**2 * (L @ L.T)

    expected = analytical_covariance(
        expanded_index,
        rho,
        sigma,
    )

    assert_close(actual, expected)


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_covariance_symmetry(expanded_index, rho):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    covariance = L @ L.T

    assert_close(
        covariance,
        covariance.T,
    )


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_covariance_positive_semidefinite(expanded_index, rho):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        rho,
    )

    eigenvalues = np.linalg.eigvalsh(
        L @ L.T
    )

    assert eigenvalues.min() >= -ATOL


# ==========================================================
# Career-gap marginalisation
# ==========================================================


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_career_gap_marginalisation(rho):

    full_years = list(range(1982, 2027))

    observed_years = [
        1982,
        1983,
        1987,
        1999,
        2000,
        2026,
    ]

    full_idx = make_index(
        {"driver": full_years}
    )

    gap_idx = make_index(
        {"driver": observed_years}
    )

    L_full = build_gap_aware_driver_drift_operator(
        full_idx,
        rho,
    )

    L_gap = build_gap_aware_driver_drift_operator(
        gap_idx,
        rho,
    )

    full_covariance = L_full @ L_full.T

    observed_rows = [
        full_idx.dy_map[("driver", year)]
        for year in observed_years
    ]

    marginal_covariance = full_covariance[
        np.ix_(observed_rows, observed_rows)
    ]

    gap_covariance = L_gap @ L_gap.T

    assert_close(
        gap_covariance,
        marginal_covariance,
    )


# ==========================================================
# Exact limiting cases
# ==========================================================


def test_zero_rho_independent_innovations(expanded_index):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        0.0,
    )

    expected = np.zeros_like(L)

    for column, key in enumerate(
        transition_keys(expanded_index)
    ):

        expected[
            expanded_index.dy_map[key],
            column,
        ] = 1.0

    np.testing.assert_array_equal(
        L,
        expected,
    )


def test_unit_root_random_walk_variance(expanded_index):

    L = build_gap_aware_driver_drift_operator(
        expanded_index,
        1.0,
    )

    covariance = L @ L.T

    careers = get_careers(expanded_index)

    for row, (driver, year) in enumerate(
        expanded_index.active_driver_years
    ):

        elapsed = year - careers[driver][0]

        assert_close(
            covariance[row, row],
            float(elapsed),
        )


def test_unit_root_gap_scale():

    idx = make_index(
        {"driver": [1982, 2026]}
    )

    L = build_gap_aware_driver_drift_operator(
        idx,
        1.0,
    )

    np.testing.assert_array_equal(
        L,
        np.array(
            [[0.0], [np.sqrt(44.0)]]
        ),
    )


# ==========================================================
# Preserve the original near-unit-root approximation
# ==========================================================


@pytest.mark.parametrize(
    "rho",
    [1.0, 0.99999999, 0.999999],
)
def test_near_unit_root_original_branch(rho):

    assert np.isclose(rho, 1.0)

    idx = make_index(
        {"driver": [2000, 2003, 2010]}
    )

    L = build_gap_aware_driver_drift_operator(
        idx,
        rho,
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [np.sqrt(3.0), 0.0],
            [
                rho**7 * np.sqrt(3.0),
                np.sqrt(7.0),
            ],
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(
        L,
        expected,
    )


def test_near_unit_root_outside_approximation():

    rho = 0.9999

    assert not np.isclose(rho, 1.0)

    idx = make_index(
        {"driver": [2000, 2003, 2010]}
    )

    L = build_gap_aware_driver_drift_operator(
        idx,
        rho,
    )

    expected = closed_form_operator(
        idx,
        rho,
    )

    assert_close(L, expected)


# ==========================================================
# State-order permutation equivariance
# ==========================================================


@pytest.mark.parametrize("seed", range(20))
def test_state_order_permutation(expanded_careers, seed):

    rng = np.random.default_rng(seed)

    original = make_index(
        expanded_careers
    )

    permutation = rng.permutation(
        original.n_driver_years
    )

    permuted = make_index(
        expanded_careers,
        state_order=permutation,
    )

    L_original = build_gap_aware_driver_drift_operator(
        original,
        PRODUCTION_RHO,
    )

    L_permuted = build_gap_aware_driver_drift_operator(
        permuted,
        PRODUCTION_RHO,
    )

    assert transition_keys(
        original
    ) == transition_keys(permuted)

    np.testing.assert_array_equal(
        L_permuted,
        L_original[permutation, :],
    )


# ==========================================================
# Randomised career populations
# ==========================================================


@pytest.mark.parametrize("seed", range(50))
def test_randomised_career_population(seed):

    rng = np.random.default_rng(seed)

    n_drivers = int(
        rng.integers(2, 12)
    )

    careers = {}

    for i in range(n_drivers):

        n_seasons = int(
            rng.integers(1, 20)
        )

        years = rng.choice(
            np.arange(1982, 2027),
            size=n_seasons,
            replace=False,
        )

        careers[f"driver_{i:02d}"] = sorted(
            int(year)
            for year in years
        )

    idx = make_index(careers)

    rho = float(
        rng.uniform(0.0, 0.99)
    )

    actual = build_gap_aware_driver_drift_operator(
        idx,
        rho,
    )

    expected = closed_form_operator(
        idx,
        rho,
    )

    assert actual.shape == (
        idx.n_driver_years,
        idx.n_driver_transitions,
    )

    assert actual.dtype == np.float64

    assert np.isfinite(actual).all()

    assert_close(actual, expected)


# ==========================================================
# Degenerate populations
# ==========================================================


@pytest.mark.parametrize(
    "careers,expected_shape",
    [
        ({}, (0, 0)),
        ({"alpha": [2026]}, (1, 0)),
        (
            {
                "alpha": [2020],
                "bravo": [2022],
                "charlie": [2026],
            },
            (3, 0),
        ),
        ({"alpha": [2020, 2021]}, (2, 1)),
    ],
)
def test_degenerate_populations(careers, expected_shape):

    idx = make_index(careers)

    L = build_gap_aware_driver_drift_operator(
        idx,
        PRODUCTION_RHO,
    )

    assert L.shape == expected_shape

    assert L.dtype == np.float64

    assert_close(
        L,
        closed_form_operator(
            idx,
            PRODUCTION_RHO,
        ),
    )


# ==========================================================
# Determinism and input protection
# ==========================================================


def test_deterministic_reconstruction(expanded_index):

    first = build_gap_aware_driver_drift_operator(
        expanded_index,
        PRODUCTION_RHO,
    )

    second = build_gap_aware_driver_drift_operator(
        expanded_index,
        PRODUCTION_RHO,
    )

    np.testing.assert_array_equal(
        first,
        second,
    )


def test_independent_memory_allocation(expanded_index):

    first = build_gap_aware_driver_drift_operator(
        expanded_index,
        PRODUCTION_RHO,
    )

    second = build_gap_aware_driver_drift_operator(
        expanded_index,
        PRODUCTION_RHO,
    )

    assert first is not second

    assert not np.shares_memory(
        first,
        second,
    )


def test_state_index_not_mutated(expanded_index):

    attributes = (
        "active_driver_years",
        "dy_map",
        "unique_drivers",
        "d_map",
        "dy_to_driver",
        "active_constructor_years",
        "csy_map",
    )

    before = {
        name: getattr(expanded_index, name).copy()
        for name in attributes
    }

    build_gap_aware_driver_drift_operator(
        expanded_index,
        PRODUCTION_RHO,
    )

    for name, original in before.items():

        current = getattr(
            expanded_index,
            name,
        )

        if isinstance(original, np.ndarray):

            np.testing.assert_array_equal(
                current,
                original,
            )

        else:

            assert current == original
