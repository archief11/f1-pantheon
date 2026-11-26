"""Frozen Round 21 regression tests for model operators."""

import hashlib

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from pantheon.config import ProjectPaths

from pantheon.features.builder import (
    FEATURE_TABLE_NAMES,
    FeatureTables,
)

from pantheon.model.indexing import (
    build_state_index,
    build_centering_weights,
)

from pantheon.model.operators import (
    weighted_centering_matrix,
)


ATOL = 1e-12
WEIGHTED_NULL_ATOL = 1e-10

PATHS = ProjectPaths.discover()

ROOT = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
    / "deterministic_inputs"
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

OPERATOR_SPECS = {
    "driver": {
        "keys": "active_driver_years",
        "weights": "dy_weight",
        "filename": "P_driver.npz",
        "shape": (1244, 1244),
        "nnz": 36076,
        "rank": 1199,
        "nullity": 45,
        "cross_season_zeros": 1511460,
    },
    "constructor": {
        "keys": "active_constructor_years",
        "weights": "csy_weight",
        "filename": "P_car.npz",
        "shape": (555, 555),
        "nnz": 7169,
        "rank": 510,
        "nullity": 45,
        "cross_season_zeros": 300856,
    },
}

pytestmark = pytest.mark.skipif(
    not ROOT.is_dir(),
    reason="Local Round 21 deterministic benchmarks unavailable.",
)


# ==========================================================
# Shared helpers
# ==========================================================


def assert_close(actual, expected, atol=ATOL):

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=atol,
    )


def directory_hashes(directory):

    return {
        str(path.relative_to(directory)):
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


# ==========================================================
# Shared benchmark fixtures
# ==========================================================


@pytest.fixture(scope="module", autouse=True)
def protect_benchmarks():

    before = directory_hashes(ROOT)

    yield

    after = directory_hashes(ROOT)

    assert after == before


@pytest.fixture(scope="module")
def features():

    tables = {}

    for name in FEATURE_TABLE_NAMES:

        df = pd.read_pickle(
            ROOT / "features" / f"{name}.pkl"
        )

        if name in MODERN_NAMES:

            df = df.drop(
                columns=["dy_a", "dy_b", "csy"]
            )

        elif name in HISTORICAL_NAMES:

            df = df.drop(
                columns=["dy", "csy"]
            )

        tables[name] = df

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


@pytest.fixture(
    scope="module",
    params=["driver", "constructor"],
)
def operator(request, idx, weights):

    name = request.param

    spec = OPERATOR_SPECS[name]

    keys = getattr(
        idx,
        spec["keys"],
    )

    raw_weights = getattr(
        weights,
        spec["weights"],
    )

    keys_before = keys.copy()
    weights_before = raw_weights.copy()

    dense = weighted_centering_matrix(
        keys,
        raw_weights,
    )

    sparse = sp.csr_matrix(
        dense,
        dtype=np.float64,
    )

    reference = sp.load_npz(
        ROOT / "operators" / spec["filename"]
    )

    years = np.array(
        [year for _, year in keys],
        dtype=int,
    )

    groups = [
        np.where(years == year)[0]
        for year in np.unique(years)
    ]

    yield {
        "name": name,
        "spec": spec,
        "keys": keys,
        "weights": raw_weights,
        "dense": dense,
        "sparse": sparse,
        "reference": reference,
        "years": years,
        "groups": groups,
    }

    assert keys == keys_before

    np.testing.assert_array_equal(
        raw_weights,
        weights_before,
    )


# ==========================================================
# Dense projection equivalence
# ==========================================================


def test_frozen_dense_shape(operator):

    assert (
        operator["dense"].shape
        == operator["spec"]["shape"]
    )


def test_frozen_dense_dtype(operator):

    assert operator["dense"].dtype == np.float64


def test_frozen_dense_finite(operator):

    assert np.isfinite(
        operator["dense"]
    ).all()


def test_frozen_dense_equivalence(operator):

    actual = operator["dense"]

    expected = operator["reference"].toarray()

    assert actual.dtype == expected.dtype

    np.testing.assert_array_equal(
        actual,
        expected,
    )


# ==========================================================
# Exact sparse representation equivalence
# ==========================================================


def test_frozen_csr_format(operator):

    assert sp.isspmatrix_csr(
        operator["sparse"]
    )

    assert sp.isspmatrix_csr(
        operator["reference"]
    )


def test_frozen_csr_shape(operator):

    assert (
        operator["sparse"].shape
        == operator["reference"].shape
        == operator["spec"]["shape"]
    )


def test_frozen_csr_dtype(operator):

    assert (
        operator["sparse"].dtype
        == operator["reference"].dtype
        == np.float64
    )


def test_frozen_csr_nnz(operator):

    assert (
        operator["sparse"].nnz
        == operator["reference"].nnz
        == operator["spec"]["nnz"]
    )


def test_frozen_csr_canonical_format(operator):

    actual = operator["sparse"]

    assert actual.has_sorted_indices
    assert actual.has_canonical_format


@pytest.mark.parametrize(
    "attribute",
    ["data", "indices", "indptr"],
)
def test_frozen_csr_array_equivalence(
    operator,
    attribute,
):

    actual = getattr(
        operator["sparse"],
        attribute,
    )

    expected = getattr(
        operator["reference"],
        attribute,
    )

    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape

    np.testing.assert_array_equal(
        actual,
        expected,
    )


# ==========================================================
# Production mathematical properties
# ==========================================================


def test_frozen_season_population(operator):

    assert len(operator["groups"]) == 45

    np.testing.assert_array_equal(
        np.unique(operator["years"]),
        np.arange(1982, 2027),
    )


def test_frozen_positive_finite_weights(operator):

    weights = operator["weights"]

    assert np.isfinite(weights).all()
    assert np.all(weights > 0)


def test_frozen_no_uniform_fallback(operator):

    weights = operator["weights"]

    for ids in operator["groups"]:

        w = weights[ids]

        assert np.isfinite(w).all()
        assert w.sum() > 0


def test_frozen_cross_season_isolation(operator):

    years = operator["years"]

    mask = (
        years[:, None] != years[None, :]
    )

    assert (
        mask.sum()
        == operator["spec"]["cross_season_zeros"]
    )

    np.testing.assert_array_equal(
        operator["dense"][mask],
        np.zeros(mask.sum()),
    )


@pytest.mark.parametrize(
    "year",
    range(1982, 2027),
)
def test_frozen_seasonal_idempotence(
    operator,
    year,
):

    ids = np.where(
        operator["years"] == year
    )[0]

    block = operator["dense"][
        np.ix_(ids, ids)
    ]

    assert_close(
        block @ block,
        block,
    )


@pytest.mark.parametrize(
    "year",
    range(1982, 2027),
)
def test_frozen_seasonal_left_null_space(
    operator,
    year,
):

    ids = np.where(
        operator["years"] == year
    )[0]

    block = operator["dense"][
        np.ix_(ids, ids)
    ]

    w = operator["weights"][ids]

    assert_close(
        w @ block,
        np.zeros(len(ids)),
        atol=WEIGHTED_NULL_ATOL,
    )

    normalized = w / w.sum()

    assert_close(
        normalized @ block,
        np.zeros(len(ids)),
    )


@pytest.mark.parametrize(
    "year",
    range(1982, 2027),
)
def test_frozen_seasonal_right_null_space(
    operator,
    year,
):

    ids = np.where(
        operator["years"] == year
    )[0]

    block = operator["dense"][
        np.ix_(ids, ids)
    ]

    assert_close(
        block @ np.ones(len(ids)),
        np.zeros(len(ids)),
    )


@pytest.mark.parametrize(
    "year",
    range(1982, 2027),
)
def test_frozen_seasonal_rank(
    operator,
    year,
):

    ids = np.where(
        operator["years"] == year
    )[0]

    block = operator["dense"][
        np.ix_(ids, ids)
    ]

    assert np.linalg.matrix_rank(
        block
    ) == len(ids) - 1


def test_frozen_global_rank_and_nullity(operator):

    P = operator["dense"]

    rank = sum(
        np.linalg.matrix_rank(
            P[np.ix_(ids, ids)]
        )
        for ids in operator["groups"]
    )

    assert rank == operator["spec"]["rank"]

    assert (
        P.shape[0] - rank
        == operator["spec"]["nullity"]
    )


def test_frozen_projection_trace(operator):

    assert_close(
        np.trace(operator["dense"]),
        float(operator["spec"]["rank"]),
    )


# ==========================================================
# Latent performance transformations
# ==========================================================


@pytest.mark.parametrize("seed", range(10))
def test_frozen_sparse_transformation(
    operator,
    seed,
):

    rng = np.random.default_rng(seed)

    x = rng.normal(
        size=operator["dense"].shape[0]
    )

    actual = operator["sparse"] @ x

    expected = operator["reference"] @ x

    np.testing.assert_array_equal(
        actual,
        expected,
    )


@pytest.mark.parametrize("seed", range(10))
def test_frozen_dense_sparse_transformation(
    operator,
    seed,
):

    rng = np.random.default_rng(seed)

    x = rng.normal(
        size=operator["dense"].shape[0]
    )

    assert_close(
        operator["dense"] @ x,
        operator["sparse"] @ x,
    )


@pytest.mark.parametrize("seed", range(10))
def test_frozen_independent_mean_subtraction(
    operator,
    seed,
):

    rng = np.random.default_rng(seed)

    x = rng.normal(
        size=operator["dense"].shape[0]
    )

    expected = x.copy()

    for ids in operator["groups"]:

        expected[ids] -= np.average(
            x[ids],
            weights=operator["weights"][ids],
        )

    assert_close(
        operator["sparse"] @ x,
        expected,
    )


@pytest.mark.parametrize("seed", range(10))
def test_frozen_weighted_mean_after_projection(
    operator,
    seed,
):

    rng = np.random.default_rng(seed)

    x = rng.normal(
        size=operator["dense"].shape[0]
    )

    centred = operator["sparse"] @ x

    for ids in operator["groups"]:

        assert_close(
            np.average(
                centred[ids],
                weights=operator["weights"][ids],
            ),
            0.0,
        )


@pytest.mark.parametrize("seed", range(10))
def test_frozen_seasonal_shift_invariance(
    operator,
    seed,
):

    rng = np.random.default_rng(seed)

    x = rng.normal(
        size=operator["dense"].shape[0]
    )

    shift = np.zeros_like(x)

    for ids in operator["groups"]:

        shift[ids] = rng.normal()

    assert_close(
        operator["sparse"] @ (x + shift),
        operator["sparse"] @ x,
    )


# ==========================================================
# Determinism and input protection
# ==========================================================


def test_frozen_deterministic_reconstruction(operator):

    repeated = weighted_centering_matrix(
        operator["keys"],
        operator["weights"],
    )

    np.testing.assert_array_equal(
        repeated,
        operator["dense"],
    )


def test_frozen_independent_allocation(operator):

    repeated = weighted_centering_matrix(
        operator["keys"],
        operator["weights"],
    )

    assert repeated is not operator["dense"]

    assert not np.shares_memory(
        repeated,
        operator["dense"],
    )


def test_frozen_complete_input_protection(
    features,
    idx,
    weights,
):

    features_before = {
        name: df.copy(deep=True)
        for name, df in features.as_dict().items()
    }

    index_before = {
        "active_driver_years":
            idx.active_driver_years.copy(),
        "active_constructor_years":
            idx.active_constructor_years.copy(),
        "unique_drivers":
            idx.unique_drivers.copy(),
        "dy_map":
            idx.dy_map.copy(),
        "csy_map":
            idx.csy_map.copy(),
        "d_map":
            idx.d_map.copy(),
        "dy_to_driver":
            idx.dy_to_driver.copy(),
    }

    dy_weight_before = weights.dy_weight.copy()
    csy_weight_before = weights.csy_weight.copy()

    weighted_centering_matrix(
        idx.active_driver_years,
        weights.dy_weight,
    )

    weighted_centering_matrix(
        idx.active_constructor_years,
        weights.csy_weight,
    )

    for name, expected in features_before.items():

        pd.testing.assert_frame_equal(
            features.as_dict()[name],
            expected,
            check_exact=True,
            check_dtype=True,
            check_index_type=True,
            check_column_type=True,
        )

    for name, expected in index_before.items():

        actual = getattr(idx, name)

        if isinstance(expected, np.ndarray):

            np.testing.assert_array_equal(
                actual,
                expected,
            )

        else:

            assert actual == expected

    np.testing.assert_array_equal(
        weights.dy_weight,
        dy_weight_before,
    )

    np.testing.assert_array_equal(
        weights.csy_weight,
        csy_weight_before,
    )


# ==========================================================
# Aggregate numerical acceptance
# ==========================================================


def test_frozen_total_dense_cells(idx, weights):

    P_driver = weighted_centering_matrix(
        idx.active_driver_years,
        weights.dy_weight,
    )

    P_car = weighted_centering_matrix(
        idx.active_constructor_years,
        weights.csy_weight,
    )

    assert P_driver.size == 1547536
    assert P_car.size == 308025

    assert P_driver.size + P_car.size == 1855561


def test_frozen_total_sparse_representation(idx, weights):

    matrices = (
        sp.csr_matrix(
            weighted_centering_matrix(
                idx.active_driver_years,
                weights.dy_weight,
            ),
            dtype=np.float64,
        ),
        sp.csr_matrix(
            weighted_centering_matrix(
                idx.active_constructor_years,
                weights.csy_weight,
            ),
            dtype=np.float64,
        ),
    )

    assert sum(
        matrix.nnz
        for matrix in matrices
    ) == 43245

    assert sum(
        getattr(matrix, attribute).size
        for matrix in matrices
        for attribute in ("data", "indices", "indptr")
    ) == 88291
