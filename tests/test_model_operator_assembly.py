'''Synthetic integration tests for consolidated model operators.'''

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import scipy.sparse as sp

from pantheon.model.indexing import (
    StateIndex,
    CenteringWeights,
)

from pantheon.model.operators import (
    ModelOperators,
    weighted_centering_matrix,
    build_gap_aware_driver_drift_operator,
    build_model_operators,
)


ATOL = 1e-12
RHO = 0.85

OPERATOR_NAMES = (
    "L_driver",
    "P_driver",
    "P_car",
)

RHO_VALUES = [
    0.0,
    0.5,
    0.85,
    0.99,
    1.0,
]


# ==========================================================
# Synthetic inputs
# ==========================================================


def make_index(driver_states, constructor_states):

    drivers = sorted({
        driver
        for driver, _ in driver_states
    })

    d_map = {
        driver: i
        for i, driver in enumerate(drivers)
    }

    return StateIndex(
        active_driver_years=list(driver_states),
        dy_map={
            key: i
            for i, key in enumerate(driver_states)
        },
        unique_drivers=drivers,
        d_map=d_map,
        dy_to_driver=np.asarray(
            [
                d_map[driver]
                for driver, _ in driver_states
            ],
            dtype=np.int64,
        ),
        active_constructor_years=list(
            constructor_states
        ),
        csy_map={
            key: i
            for i, key in enumerate(
                constructor_states
            )
        },
    )


@pytest.fixture
def idx():

    return make_index(
        driver_states=[
            ("alpha", 2020),
            ("alpha", 2021),
            ("alpha", 2023),
            ("bravo", 2020),
            ("bravo", 2021),
            ("charlie", 2023),
        ],
        constructor_states=[
            (10, 2020),
            (10, 2021),
            (10, 2023),
            (20, 2020),
            (20, 2021),
            (20, 2023),
        ],
    )


@pytest.fixture
def weights():

    return CenteringWeights(
        dy_weight=np.array(
            [1, 2, 3, 3, 2, 1],
            dtype=np.float64,
        ),
        csy_weight=np.array(
            [1, 2, 3, 3, 2, 1],
            dtype=np.float64,
        ),
    )


@pytest.fixture
def operators(idx, weights):

    return build_model_operators(
        idx,
        weights,
        rho=RHO,
    )


# ==========================================================
# Independent reference calculations
# ==========================================================


def assert_close(actual, expected):

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=ATOL,
    )


def assert_exact_csr(actual, expected):

    assert sp.isspmatrix_csr(actual)
    assert sp.isspmatrix_csr(expected)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.nnz == expected.nnz

    for name in ("data", "indices", "indptr"):

        a = getattr(actual, name)
        b = getattr(expected, name)

        assert a.dtype == b.dtype

        np.testing.assert_array_equal(a, b)


def independent_center(values, keys, weights):

    years = np.asarray(
        [year for _, year in keys],
        dtype=int,
    )

    result = values.copy()

    for year in np.unique(years):

        rows = np.flatnonzero(
            years == year
        )

        w = weights[rows]

        if not np.all(np.isfinite(w)) or w.sum() <= 0:

            w = np.ones(
                len(rows),
                dtype=float,
            )

        result[rows] -= np.average(
            values[rows],
            weights=w,
        )

    return result


def independent_drift(idx, rho, innovations):

    careers = {
        driver: []
        for driver in idx.unique_drivers
    }

    for driver, year in idx.active_driver_years:

        careers[driver].append(year)

    result = np.zeros(
        idx.n_driver_years,
        dtype=np.float64,
    )

    column = 0

    for driver in idx.unique_drivers:

        years = sorted(careers[driver])

        previous = 0.0

        for j in range(1, len(years)):

            gap = years[j] - years[j - 1]

            scale = np.sqrt(
                sum(
                    rho ** (2 * k)
                    for k in range(gap)
                )
            )

            current = (
                rho ** gap * previous
                + scale * innovations[column]
            )

            row = idx.dy_map[
                (driver, years[j])
            ]

            result[row] = current

            previous = current
            column += 1

    assert column == idx.n_driver_transitions

    return result


# ==========================================================
# Container interface
# ==========================================================


def test_container_type(operators):

    assert isinstance(
        operators,
        ModelOperators,
    )


def test_container_is_frozen(operators):

    with pytest.raises(FrozenInstanceError):

        operators.L_driver = sp.csr_matrix(
            (1, 1)
        )


def test_container_dimensions(operators):

    assert operators.n_driver_years == 6

    assert operators.n_driver_transitions == 3

    assert operators.n_constructor_years == 6


def test_container_total_nnz(operators):

    assert operators.total_nnz == 28

    assert operators.total_nnz == sum(
        matrix.nnz
        for matrix in operators.as_dict().values()
    )


def test_mapping_order(operators):

    assert tuple(
        operators.as_dict()
    ) == OPERATOR_NAMES


def test_mapping_is_fresh(operators):

    first = operators.as_dict()
    second = operators.as_dict()

    assert first is not second

    first.clear()

    assert tuple(
        operators.as_dict()
    ) == OPERATOR_NAMES


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_mapping_preserves_matrix_references(
    operators,
    name,
):

    assert (
        operators.as_dict()[name]
        is getattr(operators, name)
    )


# ==========================================================
# Sparse representation
# ==========================================================


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_canonical_float64_csr(operators, name):

    matrix = getattr(
        operators,
        name,
    )

    assert sp.isspmatrix_csr(matrix)

    assert matrix.dtype == np.float64

    assert matrix.has_sorted_indices

    assert matrix.has_canonical_format

    assert np.isfinite(matrix.data).all()

    assert np.all(matrix.data != 0.0)


@pytest.mark.parametrize(
    "name,shape,nnz",
    [
        ("L_driver", (6, 3), 4),
        ("P_driver", (6, 6), 12),
        ("P_car", (6, 6), 12),
    ],
)
def test_sparse_dimensions(
    operators,
    name,
    shape,
    nnz,
):

    matrix = getattr(
        operators,
        name,
    )

    assert matrix.shape == shape
    assert matrix.nnz == nnz


# ==========================================================
# Independent analytical matrices
# ==========================================================


def test_analytical_drift_matrix(operators):

    expected = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [
                RHO**2,
                np.sqrt(1.0 + RHO**2),
                0.0,
            ],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    assert_close(
        operators.L_driver.toarray(),
        expected,
    )


@pytest.mark.parametrize(
    "name",
    ["P_driver", "P_car"],
)
def test_analytical_centring_matrix(
    operators,
    name,
):

    expected = np.array(
        [
            [0.75, 0, 0, -0.75, 0, 0],
            [0, 0.5, 0, 0, -0.5, 0],
            [0, 0, 0.25, 0, 0, -0.25],
            [-0.25, 0, 0, 0.25, 0, 0],
            [0, -0.5, 0, 0, 0.5, 0],
            [0, 0, -0.75, 0, 0, 0.75],
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(
        getattr(operators, name).toarray(),
        expected,
    )


# ==========================================================
# Exact equivalence with individual functions
# ==========================================================


@pytest.mark.parametrize("rho", RHO_VALUES)
@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_individual_function_equivalence(
    idx,
    weights,
    rho,
    name,
):

    assembled = build_model_operators(
        idx,
        weights,
        rho=rho,
    )

    if name == "L_driver":

        expected = (
            build_gap_aware_driver_drift_operator(
                idx,
                rho,
            )
        )

    elif name == "P_driver":

        expected = weighted_centering_matrix(
            idx.active_driver_years,
            weights.dy_weight,
        )

    else:

        expected = weighted_centering_matrix(
            idx.active_constructor_years,
            weights.csy_weight,
        )

    expected = sp.csr_matrix(
        expected,
        dtype=np.float64,
    )

    assert_exact_csr(
        getattr(assembled, name),
        expected,
    )


# ==========================================================
# Complete driver and constructor transformations
# ==========================================================


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("rho", RHO_VALUES)
def test_complete_driver_transformation(
    idx,
    weights,
    rho,
    seed,
):

    rng = np.random.default_rng(seed)

    operators = build_model_operators(
        idx,
        weights,
        rho=rho,
    )

    theta_z = rng.normal(
        size=idx.n_drivers
    )

    drift_z = rng.normal(
        size=idx.n_driver_transitions
    )

    sigma_base, sigma_drift = rng.uniform(
        0.01,
        2.0,
        size=2,
    )

    baseline = (
        sigma_base
        * theta_z[idx.dy_to_driver]
    )

    innovations = sigma_drift * drift_z

    actual_drift = (
        operators.L_driver @ innovations
    )

    actual_raw = baseline + actual_drift

    actual_alpha = (
        operators.P_driver @ actual_raw
    )

    expected_drift = independent_drift(
        idx,
        rho,
        innovations,
    )

    expected_raw = (
        baseline + expected_drift
    )

    expected_alpha = independent_center(
        expected_raw,
        idx.active_driver_years,
        weights.dy_weight,
    )

    assert_close(
        actual_drift,
        expected_drift,
    )

    assert_close(
        actual_raw,
        expected_raw,
    )

    assert_close(
        actual_alpha,
        expected_alpha,
    )


@pytest.mark.parametrize("seed", range(20))
def test_complete_constructor_transformation(
    idx,
    weights,
    operators,
    seed,
):

    rng = np.random.default_rng(seed)

    car_z = rng.normal(
        size=idx.n_constructor_years
    )

    sigma_car = rng.uniform(
        0.01,
        2.0,
    )

    raw_car = sigma_car * car_z

    actual = operators.P_car @ raw_car

    expected = independent_center(
        raw_car,
        idx.active_constructor_years,
        weights.csy_weight,
    )

    assert_close(actual, expected)


# ==========================================================
# Seasonal identifiability
# ==========================================================


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize(
    "population",
    ["driver", "constructor"],
)
def test_weighted_seasonal_identifiability(
    idx,
    weights,
    operators,
    seed,
    population,
):

    rng = np.random.default_rng(seed)

    if population == "driver":

        baseline = (
            rng.normal(size=idx.n_drivers)
            [idx.dy_to_driver]
        )

        innovations = rng.normal(
            size=idx.n_driver_transitions
        )

        raw = (
            baseline
            + operators.L_driver @ innovations
        )

        values = operators.P_driver @ raw

        keys = idx.active_driver_years
        w = weights.dy_weight

    else:

        raw = rng.normal(
            size=idx.n_constructor_years
        )

        values = operators.P_car @ raw

        keys = idx.active_constructor_years
        w = weights.csy_weight

    years = np.asarray(
        [year for _, year in keys],
        dtype=int,
    )

    for year in np.unique(years):

        rows = np.flatnonzero(
            years == year
        )

        mean = np.average(
            values[rows],
            weights=w[rows],
        )

        assert abs(mean) <= ATOL


# ==========================================================
# Centring fallback integration
# ==========================================================


@pytest.mark.parametrize(
    "population",
    ["driver", "constructor"],
)
@pytest.mark.parametrize(
    "bad_weights",
    [
        [0.0, 0.0],
        [-1.0, -2.0],
        [np.nan, 1.0],
        [np.inf, 1.0],
        [-np.inf, 1.0],
    ],
)
def test_seasonal_weight_fallback(
    idx,
    weights,
    population,
    bad_weights,
):

    dy_weight = weights.dy_weight.copy()

    csy_weight = weights.csy_weight.copy()

    if population == "driver":

        dy_weight[[0, 3]] = bad_weights

        name = "P_driver"

    else:

        csy_weight[[0, 3]] = bad_weights

        name = "P_car"

    modified_weights = CenteringWeights(
        dy_weight=dy_weight,
        csy_weight=csy_weight,
    )

    actual = build_model_operators(
        idx,
        modified_weights,
        rho=RHO,
    )

    original = build_model_operators(
        idx,
        weights,
        rho=RHO,
    )

    expected = getattr(
        original,
        name,
    ).toarray()

    expected[np.ix_([0, 3], [0, 3])] = (
        np.array(
            [
                [0.5, -0.5],
                [-0.5, 0.5],
            ]
        )
    )

    np.testing.assert_array_equal(
        getattr(actual, name).toarray(),
        expected,
    )

    for other in OPERATOR_NAMES:

        if other != name:

            assert_exact_csr(
                getattr(actual, other),
                getattr(original, other),
            )


# ==========================================================
# Rho affects temporal drift only
# ==========================================================


@pytest.mark.parametrize("rho", RHO_VALUES)
def test_rho_does_not_change_centring(
    idx,
    weights,
    operators,
    rho,
):

    changed = build_model_operators(
        idx,
        weights,
        rho=rho,
    )

    assert_exact_csr(
        changed.P_driver,
        operators.P_driver,
    )

    assert_exact_csr(
        changed.P_car,
        operators.P_car,
    )


# ==========================================================
# Determinism and input protection
# ==========================================================


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_deterministic_reconstruction(
    idx,
    weights,
    operators,
    name,
):

    repeated = build_model_operators(
        idx,
        weights,
        rho=RHO,
    )

    assert_exact_csr(
        getattr(operators, name),
        getattr(repeated, name),
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_independent_allocation(
    idx,
    weights,
    operators,
    name,
):

    repeated = build_model_operators(
        idx,
        weights,
        rho=RHO,
    )

    first = getattr(operators, name)
    second = getattr(repeated, name)

    assert first is not second

    for attribute in (
        "data",
        "indices",
        "indptr",
    ):

        assert not np.shares_memory(
            getattr(first, attribute),
            getattr(second, attribute),
        )


def test_state_index_not_mutated(idx, weights):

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
        name: getattr(idx, name).copy()
        for name in attributes
    }

    build_model_operators(
        idx,
        weights,
        rho=RHO,
    )

    for name, expected in before.items():

        actual = getattr(idx, name)

        if isinstance(expected, np.ndarray):

            np.testing.assert_array_equal(
                actual,
                expected,
            )

        else:

            assert actual == expected


def test_centering_weights_not_mutated(
    idx,
    weights,
):

    driver_before = weights.dy_weight.copy()

    car_before = weights.csy_weight.copy()

    build_model_operators(
        idx,
        weights,
        rho=RHO,
    )

    np.testing.assert_array_equal(
        weights.dy_weight,
        driver_before,
    )

    np.testing.assert_array_equal(
        weights.csy_weight,
        car_before,
    )


# ==========================================================
# Degenerate populations
# ==========================================================


def test_empty_population():

    idx = make_index([], [])

    weights = CenteringWeights(
        dy_weight=np.empty(0, dtype=float),
        csy_weight=np.empty(0, dtype=float),
    )

    operators = build_model_operators(
        idx,
        weights,
        rho=RHO,
    )

    for matrix in operators.as_dict().values():

        assert sp.isspmatrix_csr(matrix)

        assert matrix.shape == (0, 0)

        assert matrix.nnz == 0

        assert matrix.dtype == np.float64

        assert matrix.has_canonical_format

    assert operators.n_driver_years == 0
    assert operators.n_driver_transitions == 0
    assert operators.n_constructor_years == 0
    assert operators.total_nnz == 0


def test_population_without_driver_transitions():

    idx = make_index(
        [
            ("alpha", 2020),
            ("bravo", 2020),
        ],
        [
            (10, 2020),
            (20, 2020),
        ],
    )

    weights = CenteringWeights(
        dy_weight=np.ones(2),
        csy_weight=np.ones(2),
    )

    operators = build_model_operators(
        idx,
        weights,
        rho=RHO,
    )

    assert operators.L_driver.shape == (2, 0)

    assert operators.L_driver.nnz == 0

    drift = operators.L_driver @ np.empty(0)

    np.testing.assert_array_equal(
        drift,
        np.zeros(2),
    )

    assert operators.P_driver.shape == (2, 2)

    assert operators.P_car.shape == (2, 2)


def test_single_state_population():

    idx = make_index(
        [("alpha", 2026)],
        [(10, 2026)],
    )

    weights = CenteringWeights(
        dy_weight=np.ones(1),
        csy_weight=np.ones(1),
    )

    operators = build_model_operators(
        idx,
        weights,
        rho=RHO,
    )

    assert operators.L_driver.shape == (1, 0)

    assert operators.P_driver.shape == (1, 1)

    assert operators.P_car.shape == (1, 1)

    assert operators.total_nnz == 0
