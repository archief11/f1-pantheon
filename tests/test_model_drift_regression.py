'''Frozen Round 21 regression tests for consolidated model operators.'''

import hashlib

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from pantheon.config import ProjectPaths, live_config

from pantheon.features.builder import (
    FEATURE_TABLE_NAMES,
    FeatureTables,
)

from pantheon.model.indexing import (
    build_state_index,
    build_centering_weights,
)

from pantheon.model.operators import (
    ModelOperators,
    build_gap_aware_driver_drift_operator,
    weighted_centering_matrix,
    build_model_operators,
)


ATOL = 1e-12

PATHS = ProjectPaths.discover()

ROOT = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
    / "deterministic_inputs"
)

if not ROOT.is_dir():

    pytest.skip(
        "Local Round 21 deterministic benchmarks unavailable",
        allow_module_level=True,
    )


OPERATOR_NAMES = (
    "L_driver",
    "P_driver",
    "P_car",
)

OPERATOR_SPECS = {
    "L_driver": {
        "shape": (1244, 985),
        "nnz": 4946,
    },
    "P_driver": {
        "shape": (1244, 1244),
        "nnz": 36076,
    },
    "P_car": {
        "shape": (555, 555),
        "nnz": 7169,
    },
}


# ==========================================================
# Benchmark protection
# ==========================================================


def directory_hashes(root):

    return {
        str(path.relative_to(root)):
            hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture(scope="module", autouse=True)
def protect_benchmarks():

    before = directory_hashes(ROOT)

    yield

    assert directory_hashes(ROOT) == before


# ==========================================================
# Frozen inputs and production reconstruction
# ==========================================================


@pytest.fixture(scope="module")
def features():

    tables = {}

    for name in FEATURE_TABLE_NAMES:

        table = pd.read_pickle(
            ROOT / "features" / f"{name}.pkl"
        )

        if name in (
            "pace_contrast",
            "pace_level",
            "q_contrast",
            "q1_level",
        ):

            table = table.drop(
                columns=["dy_a", "dy_b", "csy"]
            )

        elif name in (
            "hist_quali",
            "hist_race",
        ):

            table = table.drop(
                columns=["dy", "csy"]
            )

        tables[name] = table

    return FeatureTables(**tables)


@pytest.fixture(scope="module")
def idx(features):

    return build_state_index(features)


@pytest.fixture(scope="module")
def weights(features, idx):

    return build_centering_weights(
        features,
        idx,
    )


@pytest.fixture(scope="module")
def rho():

    cfg = live_config(
        PATHS,
        live_year=2026,
    )

    assert cfg.rho_driver == 0.85

    return cfg.rho_driver


@pytest.fixture(scope="module")
def operators(idx, weights, rho):

    return build_model_operators(
        idx,
        weights,
        rho=rho,
    )


@pytest.fixture(scope="module")
def references():

    return {
        name: sp.load_npz(
            ROOT / "operators" / f"{name}.npz"
        )
        for name in OPERATOR_NAMES
    }


@pytest.fixture(scope="module")
def careers(idx):

    result = {
        driver: []
        for driver in idx.unique_drivers
    }

    for driver, year in idx.active_driver_years:

        result[driver].append(int(year))

    for years in result.values():

        years.sort()

    return result


@pytest.fixture(scope="module")
def transitions(idx, careers):

    return [
        (driver, year)
        for driver in idx.unique_drivers
        for year in careers[driver][1:]
    ]


# ==========================================================
# Independent mathematical references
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


def innovation_scale(rho, gap):

    return np.sqrt(
        sum(
            rho ** (2 * k)
            for k in range(gap)
        )
    )


def independent_drift(
    idx,
    careers,
    rho,
    innovations,
):

    result = np.zeros(
        idx.n_driver_years,
        dtype=np.float64,
    )

    column = 0

    for driver in idx.unique_drivers:

        years = careers[driver]

        previous = 0.0

        for j in range(1, len(years)):

            gap = years[j] - years[j - 1]

            current = (
                rho ** gap * previous
                + innovation_scale(rho, gap)
                * innovations[column]
            )

            result[
                idx.dy_map[(driver, years[j])]
            ] = current

            previous = current

            column += 1

    assert column == idx.n_driver_transitions

    return result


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

        result[rows] -= np.average(
            values[rows],
            weights=weights[rows],
        )

    return result


@pytest.fixture(scope="module")
def analytical_drift(idx, careers, rho):

    expected = np.zeros(
        (
            idx.n_driver_years,
            idx.n_driver_transitions,
        ),
        dtype=np.float64,
    )

    column = 0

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

            for year in years[j:]:

                row = idx.dy_map[
                    (driver, year)
                ]

                expected[row, column] = (
                    scale
                    * rho ** (year - innovation_year)
                )

            column += 1

    assert column == idx.n_driver_transitions

    return expected


@pytest.fixture(scope="module")
def analytical_covariance(idx, careers, rho):

    expected = np.zeros(
        (
            idx.n_driver_years,
            idx.n_driver_years,
        ),
        dtype=np.float64,
    )

    for driver, years in careers.items():

        first_year = years[0]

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
                    - first_year
                )

                variance = sum(
                    rho ** (2 * k)
                    for k in range(elapsed)
                )

                expected[i, j] = (
                    rho ** abs(year_i - year_j)
                    * variance
                )

    return expected


# ==========================================================
# Production population
# ==========================================================


def test_production_state_dimensions(idx):

    assert idx.n_drivers == 259

    assert idx.n_driver_years == 1244

    assert idx.n_constructor_years == 555

    assert idx.n_driver_transitions == 985


def test_production_container_dimensions(operators):

    assert isinstance(
        operators,
        ModelOperators,
    )

    assert operators.n_driver_years == 1244

    assert operators.n_driver_transitions == 985

    assert operators.n_constructor_years == 555

    assert operators.total_nnz == 48191


def test_production_career_structure(careers):

    assert len(careers) == 259

    assert sum(
        len(years) == 1
        for years in careers.values()
    ) == 62

    assert max(
        len(years)
        for years in careers.values()
    ) == 23


def test_production_gap_distribution(careers):

    gaps = [
        years[j] - years[j - 1]
        for years in careers.values()
        for j in range(1, len(years))
    ]

    values, counts = np.unique(
        gaps,
        return_counts=True,
    )

    actual = dict(
        zip(values, counts)
    )

    assert actual == {
        1: 911,
        2: 43,
        3: 17,
        4: 8,
        5: 2,
        6: 1,
        9: 1,
        10: 2,
    }


# ==========================================================
# Sparse representation and exact frozen equivalence
# ==========================================================


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_production_sparse_dimensions(
    operators,
    name,
):

    matrix = getattr(
        operators,
        name,
    )

    spec = OPERATOR_SPECS[name]

    assert matrix.shape == spec["shape"]

    assert matrix.nnz == spec["nnz"]


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_production_canonical_csr(
    operators,
    name,
):

    matrix = getattr(
        operators,
        name,
    )

    assert sp.isspmatrix_csr(matrix)

    assert matrix.dtype == np.float64

    assert matrix.has_canonical_format

    assert matrix.has_sorted_indices

    assert np.isfinite(matrix.data).all()

    assert np.all(matrix.data != 0.0)


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_exact_frozen_dense_matrix(
    operators,
    references,
    name,
):

    np.testing.assert_array_equal(
        getattr(operators, name).toarray(),
        references[name].toarray(),
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
@pytest.mark.parametrize(
    "attribute",
    ["data", "indices", "indptr"],
)
def test_exact_frozen_csr_array(
    operators,
    references,
    name,
    attribute,
):

    actual = getattr(
        getattr(operators, name),
        attribute,
    )

    expected = getattr(
        references[name],
        attribute,
    )

    assert actual.dtype == expected.dtype

    np.testing.assert_array_equal(
        actual,
        expected,
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_exact_individual_function_equivalence(
    idx,
    weights,
    rho,
    operators,
    name,
):

    if name == "L_driver":

        dense = build_gap_aware_driver_drift_operator(
            idx,
            rho,
        )

    elif name == "P_driver":

        dense = weighted_centering_matrix(
            idx.active_driver_years,
            weights.dy_weight,
        )

    else:

        dense = weighted_centering_matrix(
            idx.active_constructor_years,
            weights.csy_weight,
        )

    expected = sp.csr_matrix(
        dense,
        dtype=np.float64,
    )

    assert_exact_csr(
        getattr(operators, name),
        expected,
    )


def test_aggregate_operator_dimensions(operators):

    matrices = operators.as_dict()

    assert tuple(matrices) == OPERATOR_NAMES

    dense_cells = sum(
        matrix.shape[0] * matrix.shape[1]
        for matrix in matrices.values()
    )

    csr_cells = sum(
        matrix.data.size
        + matrix.indices.size
        + matrix.indptr.size
        for matrix in matrices.values()
    )

    assert dense_cells == 3080901

    assert csr_cells == 99428

    assert operators.total_nnz == 48191


# ==========================================================
# Independent temporal structure
# ==========================================================


def test_independent_analytical_drift(
    operators,
    analytical_drift,
):

    assert_close(
        operators.L_driver.toarray(),
        analytical_drift,
    )


def test_independent_structural_nonzeros(
    operators,
    analytical_drift,
):

    np.testing.assert_array_equal(
        operators.L_driver.toarray() != 0.0,
        analytical_drift != 0.0,
    )


def test_initial_zero_rows(
    idx,
    careers,
    operators,
):

    rows = [
        idx.dy_map[(driver, years[0])]
        for driver, years in careers.items()
    ]

    assert len(rows) == 259

    assert operators.L_driver[rows, :].nnz == 0


def test_cross_driver_isolation(
    idx,
    transitions,
    operators,
):

    coo = operators.L_driver.tocoo()

    row_drivers = np.asarray(
        [
            driver
            for driver, _ in idx.active_driver_years
        ]
    )

    column_drivers = np.asarray(
        [
            driver
            for driver, _ in transitions
        ]
    )

    np.testing.assert_array_equal(
        row_drivers[coo.row],
        column_drivers[coo.col],
    )


def test_temporal_causality(
    idx,
    transitions,
    operators,
):

    coo = operators.L_driver.tocoo()

    row_years = np.asarray(
        [
            year
            for _, year in idx.active_driver_years
        ]
    )

    column_years = np.asarray(
        [
            year
            for _, year in transitions
        ]
    )

    assert np.all(
        row_years[coo.row]
        >= column_years[coo.col]
    )


def test_full_column_rank_by_structure(
    idx,
    transitions,
    operators,
):

    rows = [
        idx.dy_map[key]
        for key in transitions
    ]

    block = (
        operators.L_driver[rows, :]
        .toarray()
    )

    assert block.shape == (985, 985)

    assert np.all(
        np.diag(block) > 0.0
    )

    assert np.count_nonzero(
        np.triu(block, k=1)
    ) == 0


def test_independent_prior_covariance(
    operators,
    analytical_covariance,
):

    L = operators.L_driver

    actual = (L @ L.T).toarray()

    assert_close(
        actual,
        analytical_covariance,
    )


# ==========================================================
# Complete latent ability transformations
# ==========================================================


@pytest.fixture(scope="module", params=range(20))
def latent_trial(
    request,
    idx,
    careers,
    weights,
    rho,
    operators,
    references,
):

    rng = np.random.default_rng(
        request.param
    )

    theta_z = rng.normal(
        size=idx.n_drivers
    )

    drift_z = rng.normal(
        size=idx.n_driver_transitions
    )

    car_z = rng.normal(
        size=idx.n_constructor_years
    )

    sigma_base, sigma_drift, sigma_car = (
        rng.uniform(0.01, 2.0, size=3)
    )

    baseline = (
        sigma_base
        * theta_z[idx.dy_to_driver]
    )

    innovations = sigma_drift * drift_z

    raw_car = sigma_car * car_z

    actual_drift = (
        operators.L_driver @ innovations
    )

    actual_raw = baseline + actual_drift

    actual_alpha = (
        operators.P_driver @ actual_raw
    )

    actual_car = (
        operators.P_car @ raw_car
    )

    frozen_drift = (
        references["L_driver"] @ innovations
    )

    frozen_raw = baseline + frozen_drift

    frozen_alpha = (
        references["P_driver"] @ frozen_raw
    )

    frozen_car = (
        references["P_car"] @ raw_car
    )

    expected_drift = independent_drift(
        idx,
        careers,
        rho,
        innovations,
    )

    expected_raw = baseline + expected_drift

    expected_alpha = independent_center(
        expected_raw,
        idx.active_driver_years,
        weights.dy_weight,
    )

    expected_car = independent_center(
        raw_car,
        idx.active_constructor_years,
        weights.csy_weight,
    )

    return {
        "actual": {
            "drift": actual_drift,
            "raw": actual_raw,
            "alpha": actual_alpha,
            "car": actual_car,
        },
        "frozen": {
            "drift": frozen_drift,
            "raw": frozen_raw,
            "alpha": frozen_alpha,
            "car": frozen_car,
        },
        "independent": {
            "drift": expected_drift,
            "raw": expected_raw,
            "alpha": expected_alpha,
            "car": expected_car,
        },
    }


@pytest.mark.parametrize(
    "name",
    ["drift", "raw", "alpha", "car"],
)
def test_exact_frozen_latent_transformation(
    latent_trial,
    name,
):

    np.testing.assert_array_equal(
        latent_trial["actual"][name],
        latent_trial["frozen"][name],
    )


@pytest.mark.parametrize(
    "name",
    ["drift", "raw", "alpha", "car"],
)
def test_independent_latent_transformation(
    latent_trial,
    name,
):

    assert_close(
        latent_trial["actual"][name],
        latent_trial["independent"][name],
    )


@pytest.mark.parametrize(
    "population",
    ["driver", "constructor"],
)
def test_complete_seasonal_identifiability(
    latent_trial,
    idx,
    weights,
    population,
):

    if population == "driver":

        values = latent_trial["actual"]["alpha"]

        keys = idx.active_driver_years

        w = weights.dy_weight

    else:

        values = latent_trial["actual"]["car"]

        keys = idx.active_constructor_years

        w = weights.csy_weight

    years = np.asarray(
        [year for _, year in keys],
        dtype=int,
    )

    assert len(np.unique(years)) == 45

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
# Determinism and independent allocation
# ==========================================================


@pytest.fixture(scope="module")
def repeated_operators(idx, weights, rho):

    return build_model_operators(
        idx,
        weights,
        rho=rho,
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_deterministic_reconstruction(
    operators,
    repeated_operators,
    name,
):

    assert_exact_csr(
        getattr(operators, name),
        getattr(repeated_operators, name),
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_independent_memory_allocation(
    operators,
    repeated_operators,
    name,
):

    first = getattr(
        operators,
        name,
    )

    second = getattr(
        repeated_operators,
        name,
    )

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


# ==========================================================
# Input protection
# ==========================================================


def test_state_index_not_mutated(
    idx,
    weights,
    rho,
):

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
        rho=rho,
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
    rho,
):

    driver_before = weights.dy_weight.copy()

    car_before = weights.csy_weight.copy()

    build_model_operators(
        idx,
        weights,
        rho=rho,
    )

    np.testing.assert_array_equal(
        weights.dy_weight,
        driver_before,
    )

    np.testing.assert_array_equal(
        weights.csy_weight,
        car_before,
    )


def test_feature_tables_not_mutated(
    features,
    rho,
):

    before = {
        name: table.copy(deep=True)
        for name, table in features.as_dict().items()
    }

    idx = build_state_index(features)

    weights = build_centering_weights(
        features,
        idx,
    )

    build_model_operators(
        idx,
        weights,
        rho=rho,
    )

    for name, expected in before.items():

        pd.testing.assert_frame_equal(
            features.as_dict()[name],
            expected,
            check_exact=True,
            check_dtype=True,
        )
