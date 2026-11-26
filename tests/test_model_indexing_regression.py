"""Round 21 numerical regression tests for model indexing."""

import hashlib
import math
import warnings

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from pantheon.config import (
    ProjectPaths,
    historical_config,
    live_config,
)

from pantheon.data.ergast import load_raw_tables
from pantheon.data.jolpica import JolpicaClient, CacheMode
from pantheon.data.augmentation import augment_2025
from pantheon.data.corrections import (
    apply_miami_qualifying_correction,
)
from pantheon.data.live import augment_live_season

from pantheon.features.builder import (
    FEATURE_TABLE_NAMES,
    FeatureTables,
    build_features,
)

from pantheon.model.indexing import (
    build_state_index,
    build_centering_weights,
    attach_model_indices,
)


PATHS = ProjectPaths.discover()

BENCHMARK = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
)

ROOT = BENCHMARK / "deterministic_inputs"

CACHE_2025 = BENCHMARK / "jolpica_cache" / "2025"
CACHE_LIVE = BENCHMARK / "jolpica_cache" / "2026_live"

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

INDEXED_NAMES = MODERN_NAMES + HISTORICAL_NAMES

RAW_NAMES = (
    "races",
    "drivers",
    "results",
    "laps",
    "qualifying",
    "constructors",
    "status",
)

pytestmark = pytest.mark.skipif(
    not ROOT.is_dir(),
    reason="Local Round 21 deterministic benchmarks unavailable.",
)


# ==========================================================
# Shared helpers
# ==========================================================


def assert_exact_frame(actual, expected):

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


def directory_hashes(directory):

    return {
        str(path.relative_to(directory)):
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def reconstruct_projection(keys, weights):

    """Independent reproduction of notebook centring arithmetic.

    This is a diagnostic reference, not a production operator.
    """

    P = np.eye(
        len(keys),
        dtype=float,
    )

    years = np.array(
        [year for _, year in keys],
        dtype=int,
    )

    for year in np.unique(years):

        ids = np.where(years == year)[0]

        w = weights[ids].copy()

        if not np.all(np.isfinite(w)) or w.sum() <= 0:

            w = np.ones(
                len(ids),
                dtype=float,
            )

        w /= w.sum()

        P[np.ix_(ids, ids)] -= (
            np.ones((len(ids), 1))
            @ w[None, :]
        )

    return sp.csr_matrix(
        P,
        dtype=np.float64,
    )


def assert_exact_csr(actual, expected):

    assert sp.isspmatrix_csr(actual)
    assert sp.isspmatrix_csr(expected)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.nnz == expected.nnz

    for attribute in ("data", "indices", "indptr"):

        a = getattr(actual, attribute)
        b = getattr(expected, attribute)

        assert a.dtype == b.dtype

        np.testing.assert_array_equal(a, b)


def independent_centering_weights(features, idx):

    dy_weight = np.zeros(
        idx.n_driver_years,
        dtype=np.float64,
    )

    csy_weight = np.zeros(
        idx.n_constructor_years,
        dtype=np.float64,
    )

    accepted = []
    excluded = 0

    sources = (
        (features.df_pace, "pace_weight"),
        (features.df_quali, "quali_weight"),
        (features.hist_quali, None),
        (features.hist_race, None),
    )

    for df, weight_column in sources:

        dy = np.asarray(
            [
                idx.dy_map.get(
                    (driver, int(year)),
                    -1,
                )
                for driver, year in zip(
                    df["driver"],
                    df["year"],
                )
            ],
            dtype=np.int64,
        )

        csy = np.asarray(
            [
                idx.csy_map.get(
                    (int(constructor), int(year)),
                    -1,
                )
                for constructor, year in zip(
                    df["constructorId"],
                    df["year"],
                )
            ],
            dtype=np.int64,
        )

        if weight_column is None:

            w = np.ones(
                len(df),
                dtype=np.float64,
            )

        else:

            w = df[weight_column].to_numpy(
                dtype=np.float64
            )

        valid = (dy >= 0) & (csy >= 0)

        np.add.at(
            dy_weight,
            dy[valid],
            w[valid],
        )

        np.add.at(
            csy_weight,
            csy[valid],
            w[valid],
        )

        accepted.extend(
            w[valid].tolist()
        )

        excluded += int((~valid).sum())

    return {
        "dy_weight": dy_weight,
        "csy_weight": csy_weight,
        "accepted_rows": len(accepted),
        "excluded_rows": excluded,
        "total_weight": math.fsum(accepted),
    }


# ==========================================================
# Benchmark fixtures
# ==========================================================


@pytest.fixture(scope="module", autouse=True)
def protect_benchmarks():

    directories = [
        directory
        for directory in (
            ROOT,
            CACHE_2025,
            CACHE_LIVE,
        )
        if directory.is_dir()
    ]

    before = {
        directory: directory_hashes(directory)
        for directory in directories
    }

    yield

    after = {
        directory: directory_hashes(directory)
        for directory in directories
    }

    assert after == before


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

    for name, df in reference_features.items():

        if name in MODERN_NAMES:

            tables[name] = df.drop(
                columns=["dy_a", "dy_b", "csy"]
            )

        elif name in HISTORICAL_NAMES:

            tables[name] = df.drop(
                columns=["dy", "csy"]
            )

        else:

            tables[name] = df.copy(deep=True)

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
def indexed(features, idx):

    return attach_model_indices(
        features,
        idx,
    )


@pytest.fixture(scope="module")
def independent_weights(features, idx):

    return independent_centering_weights(
        features,
        idx,
    )


@pytest.fixture(scope="module")
def reference_states():

    return {
        name: pd.read_csv(
            ROOT / "index" / f"{name}.csv"
        )
        for name in (
            "driver_states",
            "constructor_states",
            "drivers",
        )
    }


# ==========================================================
# State index equivalence
# ==========================================================


@pytest.mark.parametrize(
    "attribute, expected",
    [
        ("n_drivers", 259),
        ("n_driver_years", 1244),
        ("n_constructor_years", 555),
        ("n_driver_transitions", 985),
    ],
)
def test_frozen_state_dimensions(
    idx,
    attribute,
    expected,
):

    assert getattr(idx, attribute) == expected


def test_frozen_driver_states(
    idx,
    reference_states,
):

    actual = pd.DataFrame(
        [
            (i, driver, year)
            for i, (driver, year) in enumerate(
                idx.active_driver_years
            )
        ],
        columns=[
            "state_index",
            "driver",
            "year",
        ],
    )

    assert_exact_frame(
        actual,
        reference_states["driver_states"],
    )


def test_frozen_constructor_states(
    idx,
    reference_states,
):

    actual = pd.DataFrame(
        [
            (i, constructor, year)
            for i, (constructor, year) in enumerate(
                idx.active_constructor_years
            )
        ],
        columns=[
            "state_index",
            "constructorId",
            "year",
        ],
    )

    assert_exact_frame(
        actual,
        reference_states["constructor_states"],
    )


def test_frozen_unique_drivers(
    idx,
    reference_states,
):

    actual = pd.DataFrame(
        [
            (i, driver)
            for i, driver in enumerate(
                idx.unique_drivers
            )
        ],
        columns=[
            "driver_index",
            "driver",
        ],
    )

    assert_exact_frame(
        actual,
        reference_states["drivers"],
    )


def test_frozen_driver_year_mapping(
    idx,
    reference_states,
):

    expected = {
        (row.driver, int(row.year)):
        int(row.state_index)
        for row in reference_states[
            "driver_states"
        ].itertuples(index=False)
    }

    assert idx.dy_map == expected


def test_frozen_constructor_year_mapping(
    idx,
    reference_states,
):

    expected = {
        (int(row.constructorId), int(row.year)):
        int(row.state_index)
        for row in reference_states[
            "constructor_states"
        ].itertuples(index=False)
    }

    assert idx.csy_map == expected


def test_frozen_unique_driver_mapping(
    idx,
    reference_states,
):

    expected = {
        row.driver: int(row.driver_index)
        for row in reference_states[
            "drivers"
        ].itertuples(index=False)
    }

    assert idx.d_map == expected


def test_frozen_driver_mapping_array(idx):

    expected = np.load(
        ROOT / "index" / "dy_to_driver.npy",
        allow_pickle=False,
    )

    assert idx.dy_to_driver.dtype == expected.dtype

    np.testing.assert_array_equal(
        idx.dy_to_driver,
        expected,
    )


def test_frozen_live_state_population(idx):

    assert sum(
        year == 2026
        for _, year in idx.active_driver_years
    ) == 25

    assert sum(
        year == 2026
        for _, year in idx.active_constructor_years
    ) == 11


# ==========================================================
# Centring weight equivalence
# ==========================================================


@pytest.mark.parametrize(
    "attribute",
    ["dy_weight", "csy_weight"],
)
def test_independent_raw_centering_weights(
    weights,
    independent_weights,
    attribute,
):

    actual = getattr(weights, attribute)

    expected = independent_weights[attribute]

    assert actual.dtype == np.float64

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_frozen_centering_source_coverage(
    independent_weights,
):

    assert independent_weights[
        "accepted_rows"
    ] == 40673

    assert independent_weights[
        "excluded_rows"
    ] == 0


@pytest.mark.parametrize(
    "attribute",
    ["dy_weight", "csy_weight"],
)
def test_frozen_global_weight_conservation(
    weights,
    independent_weights,
    attribute,
):

    actual = getattr(weights, attribute)

    np.testing.assert_allclose(
        actual.sum(),
        independent_weights["total_weight"],
        rtol=0,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "year",
    range(1982, 2027),
)
def test_frozen_seasonal_weight_conservation(
    idx,
    weights,
    year,
):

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

    dy_total = weights.dy_weight[dy_ids].sum()
    csy_total = weights.csy_weight[csy_ids].sum()

    assert dy_total > 0
    assert csy_total > 0

    np.testing.assert_allclose(
        dy_total,
        csy_total,
        rtol=0,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "keys_attribute, weights_attribute, filename",
    [
        (
            "active_driver_years",
            "dy_weight",
            "P_driver.npz",
        ),
        (
            "active_constructor_years",
            "csy_weight",
            "P_car.npz",
        ),
    ],
)
def test_frozen_diagnostic_projection(
    idx,
    weights,
    keys_attribute,
    weights_attribute,
    filename,
):

    actual = reconstruct_projection(
        getattr(idx, keys_attribute),
        getattr(weights, weights_attribute),
    )

    expected = sp.load_npz(
        ROOT / "operators" / filename
    )

    assert_exact_csr(actual, expected)


# ==========================================================
# Indexed likelihood equivalence
# ==========================================================


@pytest.mark.parametrize("name", INDEXED_NAMES)
def test_frozen_indexed_observations(
    indexed,
    reference_features,
    name,
):

    assert_exact_frame(
        indexed.as_dict()[name],
        reference_features[name],
    )


@pytest.mark.parametrize("name", INDEXED_NAMES)
def test_frozen_reverse_mapping(
    indexed,
    idx,
    name,
):

    df = indexed.as_dict()[name]

    if name in MODERN_NAMES:

        driver_columns = (
            ("dy_a", "driver_a"),
            ("dy_b", "driver_b"),
        )

    else:

        driver_columns = (
            ("dy", "driver"),
        )

    for index_column, driver_column in driver_columns:

        values = df[index_column].to_numpy()

        assert values.dtype == np.int64

        assert np.all(values >= 0)

        assert np.all(
            values < idx.n_driver_years
        )

        recovered = [
            idx.active_driver_years[int(i)]
            for i in values
        ]

        expected = [
            (driver, int(year))
            for driver, year in zip(
                df[driver_column],
                df["year"],
            )
        ]

        assert recovered == expected

    values = df["csy"].to_numpy()

    assert values.dtype == np.int64
    assert np.all(values >= 0)

    assert np.all(
        values < idx.n_constructor_years
    )

    recovered = [
        idx.active_constructor_years[int(i)]
        for i in values
    ]

    expected = [
        (int(constructor), int(year))
        for constructor, year in zip(
            df["constructorId"],
            df["year"],
        )
    ]

    assert recovered == expected


@pytest.mark.parametrize(
    "attribute, expected",
    [
        ("n_modern_observations", 25102),
        ("n_historical_rankings", 8216),
        ("n_likelihood_input_rows", 33318),
    ],
)
def test_frozen_observation_dimensions(
    indexed,
    attribute,
    expected,
):

    assert getattr(indexed, attribute) == expected


def test_frozen_index_cell_count(indexed):

    modern_cells = sum(
        len(df) * 3
        for df in indexed.modern_observations.values()
    )

    historical_cells = sum(
        len(df) * 2
        for df in indexed.historical_rankings.values()
    )

    assert modern_cells == 75306
    assert historical_cells == 16432

    assert modern_cells + historical_cells == 91738


def test_frozen_complete_table_cell_count(indexed):

    assert sum(
        df.size
        for df in indexed.as_dict().values()
    ) == 441994


def test_frozen_q1_dataframe_index(
    indexed,
    reference_features,
):

    actual = indexed.q1_level.index

    expected = reference_features[
        "q1_level"
    ].index

    pd.testing.assert_index_equal(
        actual,
        expected,
        exact=True,
    )

    assert not actual.equals(
        pd.RangeIndex(len(actual))
    )


# ==========================================================
# Complete source-to-index reconstruction
# ==========================================================


@pytest.fixture(scope="module")
def reconstructed():

    if not CACHE_2025.is_dir():

        pytest.skip("Local 2025 cache unavailable.")

    if not CACHE_LIVE.is_dir():

        pytest.skip("Local 2026 cache unavailable.")

    cfg_historical = historical_config(PATHS)

    cfg_live = live_config(
        PATHS,
        live_year=2026,
    )

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError(
            "Network access attempted."
        ),
    ) as network_guard, patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Frozen pickle used during construction."
        ),
    ) as pickle_guard:

        raw = load_raw_tables(cfg_historical)

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                FutureWarning,
            )

            with JolpicaClient(
                CACHE_2025,
                mode=CacheMode.OFFLINE,
            ) as client:

                augment_2025(
                    raw,
                    cfg_historical,
                    client,
                    use_snapshot=True,
                    write_snapshot=False,
                    refresh=False,
                )

        corrected = apply_miami_qualifying_correction(
            raw
        )

        assert corrected == 20

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                FutureWarning,
            )

            warnings.filterwarnings(
                "ignore",
                message="Unknown live circuit references: madring",
                category=RuntimeWarning,
            )

            with JolpicaClient(
                CACHE_LIVE,
                mode=CacheMode.OFFLINE,
            ) as client:

                live = augment_live_season(
                    raw,
                    cfg_live,
                    client,
                    refresh=False,
                    write_snapshot=False,
                )

        assert live.completed_grands_prix == 21
        assert live.scheduled_grands_prix == 23
        assert live.latest_completed_round == 21

        raw_before = {
            name: getattr(raw, name).copy(deep=True)
            for name in RAW_NAMES
        }

        features = build_features(
            raw,
            cfg_live,
        )

        features_before = {
            name: df.copy(deep=True)
            for name, df in features.as_dict().items()
        }

        idx = build_state_index(features)

        weights = build_centering_weights(
            features,
            idx,
        )

        indexed = attach_model_indices(
            features,
            idx,
        )

        assert network_guard.call_count == 0
        assert pickle_guard.call_count == 0

    complete_tables = features.as_dict()

    complete_tables.update(
        indexed.as_dict()
    )

    return {
        "raw": raw,
        "raw_before": raw_before,
        "features": features,
        "features_before": features_before,
        "idx": idx,
        "weights": weights,
        "indexed": indexed,
        "complete_tables": complete_tables,
    }


@pytest.mark.parametrize("name", RAW_NAMES)
def test_end_to_end_raw_data(
    reconstructed,
    name,
):

    expected = pd.read_pickle(
        ROOT / "raw" / f"{name}.pkl"
    )

    actual = getattr(
        reconstructed["raw"],
        name,
    )

    assert_exact_frame(actual, expected)


@pytest.mark.parametrize(
    "name",
    FEATURE_TABLE_NAMES,
)
def test_end_to_end_complete_features(
    reconstructed,
    reference_features,
    name,
):

    actual = reconstructed[
        "complete_tables"
    ][name]

    expected = reference_features[name]

    assert_exact_frame(actual, expected)


@pytest.mark.parametrize(
    "attribute",
    [
        "active_driver_years",
        "active_constructor_years",
        "unique_drivers",
        "dy_map",
        "csy_map",
        "d_map",
        "dy_to_driver",
    ],
)
def test_end_to_end_state_index(
    reconstructed,
    idx,
    attribute,
):

    actual = getattr(
        reconstructed["idx"],
        attribute,
    )

    expected = getattr(
        idx,
        attribute,
    )

    if isinstance(expected, np.ndarray):

        assert actual.dtype == expected.dtype

        np.testing.assert_array_equal(
            actual,
            expected,
        )

    else:

        assert actual == expected


@pytest.mark.parametrize(
    "attribute",
    ["dy_weight", "csy_weight"],
)
def test_end_to_end_centering_weights(
    reconstructed,
    weights,
    attribute,
):

    actual = getattr(
        reconstructed["weights"],
        attribute,
    )

    expected = getattr(
        weights,
        attribute,
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "keys_attribute, weights_attribute, filename",
    [
        (
            "active_driver_years",
            "dy_weight",
            "P_driver.npz",
        ),
        (
            "active_constructor_years",
            "csy_weight",
            "P_car.npz",
        ),
    ],
)
def test_end_to_end_diagnostic_projection(
    reconstructed,
    keys_attribute,
    weights_attribute,
    filename,
):

    actual = reconstruct_projection(
        getattr(
            reconstructed["idx"],
            keys_attribute,
        ),
        getattr(
            reconstructed["weights"],
            weights_attribute,
        ),
    )

    expected = sp.load_npz(
        ROOT / "operators" / filename
    )

    assert_exact_csr(actual, expected)


@pytest.mark.parametrize("name", RAW_NAMES)
def test_end_to_end_raw_input_protection(
    reconstructed,
    name,
):

    actual = getattr(
        reconstructed["raw"],
        name,
    )

    expected = reconstructed[
        "raw_before"
    ][name]

    assert_exact_frame(actual, expected)


@pytest.mark.parametrize(
    "name",
    FEATURE_TABLE_NAMES,
)
def test_end_to_end_feature_input_protection(
    reconstructed,
    name,
):

    actual = reconstructed[
        "features"
    ].as_dict()[name]

    expected = reconstructed[
        "features_before"
    ][name]

    assert_exact_frame(actual, expected)


def test_end_to_end_total_table_cells(
    reconstructed,
):

    raw_cells = sum(
        getattr(
            reconstructed["raw"],
            name,
        ).size
        for name in RAW_NAMES
    )

    feature_cells = sum(
        df.size
        for df in reconstructed[
            "complete_tables"
        ].values()
    )

    assert raw_cells == 4471925
    assert feature_cells == 849394

    assert raw_cells + feature_cells == 5321319


# ==========================================================
# Production centring operator integration
# ==========================================================


@pytest.mark.parametrize(
    "keys_attribute, weights_attribute, filename",
    [
        (
            "active_driver_years",
            "dy_weight",
            "P_driver.npz",
        ),
        (
            "active_constructor_years",
            "csy_weight",
            "P_car.npz",
        ),
    ],
    ids=["driver", "constructor"],
)
def test_end_to_end_production_centering_equivalence(
    reconstructed,
    keys_attribute,
    weights_attribute,
    filename,
):
    """Compare raw-data-derived production operators with frozen CSR."""

    from pantheon.config import ProjectPaths
    from pantheon.model.operators import weighted_centering_matrix

    idx = reconstructed["idx"]
    weights = reconstructed["weights"]

    keys = getattr(idx, keys_attribute)
    raw_weights = getattr(weights, weights_attribute)

    keys_before = keys.copy()
    weights_before = raw_weights.copy()

    dense = weighted_centering_matrix(
        keys,
        raw_weights,
    )

    actual = sp.csr_matrix(
        dense,
        dtype=np.float64,
    )

    reference_path = (
        ProjectPaths.discover().benchmarks_dir
        / "v2.2-live-r21"
        / "deterministic_inputs"
        / "operators"
        / filename
    )

    expected = sp.load_npz(reference_path)

    assert actual.has_sorted_indices
    assert actual.has_canonical_format

    np.testing.assert_array_equal(
        dense,
        expected.toarray(),
    )

    assert_exact_csr(
        actual,
        expected,
    )

    assert keys == keys_before

    np.testing.assert_array_equal(
        raw_weights,
        weights_before,
    )


@pytest.mark.parametrize(
    "keys_attribute, weights_attribute",
    [
        ("active_driver_years", "dy_weight"),
        ("active_constructor_years", "csy_weight"),
    ],
    ids=["driver", "constructor"],
)
def test_end_to_end_production_centering_independent_reference(
    reconstructed,
    keys_attribute,
    weights_attribute,
):
    """Compare production centring with independent mean subtraction."""

    from pantheon.model.operators import weighted_centering_matrix

    idx = reconstructed["idx"]
    weights = reconstructed["weights"]

    keys = getattr(idx, keys_attribute)
    raw_weights = getattr(weights, weights_attribute)

    actual = weighted_centering_matrix(
        keys,
        raw_weights,
    )

    years = np.array(
        [year for _, year in keys],
        dtype=int,
    )

    rng = np.random.default_rng(42)

    for _ in range(10):

        x = rng.normal(size=len(keys))

        expected = x.copy()

        for year in np.unique(years):

            ids = np.where(years == year)[0]

            expected[ids] -= np.average(
                x[ids],
                weights=raw_weights[ids],
            )

        np.testing.assert_allclose(
            actual @ x,
            expected,
            rtol=0,
            atol=1e-12,
        )
