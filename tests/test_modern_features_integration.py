"""Independent Round 21 modern feature reconstruction tests."""

from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pantheon.config import (
    ProjectPaths,
    live_config,
)

from pantheon.data.ergast import RawTables

from pantheon.features.familiarity import (
    attach_centered_familiarity,
    build_familiarity_model,
)

from pantheon.features.pace import build_base_pace

from pantheon.features.qualifying import (
    build_base_qualifying,
)

from pantheon.features.observations import (
    PAIR_COLUMNS,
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
)

RAW_NAMES = (
    "races",
    "drivers",
    "results",
    "laps",
    "qualifying",
    "constructors",
    "status",
)

LOOKUP_NAMES = (
    "driver_ref",
    "driver_id",
    "constructor_ref",
    "status_map",
)

FOUNDATIONAL_NAMES = (
    "driver_event_cov",
    "df_pace",
    "df_quali",
)

MODERN_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)

FEATURE_NAMES = (
    FOUNDATIONAL_NAMES
    + MODERN_NAMES
)

INDEX_COLUMNS = [
    "dy_a",
    "dy_b",
    "csy",
]

EXPECTED_SHAPES = {
    "driver_event_cov": (27610, 3),
    "df_pace": (11381, 10),
    "df_quali": (21076, 10),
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
# Shared assertions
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


# ==========================================================
# Benchmark and raw data fixtures
# ==========================================================


@pytest.fixture(scope="module")
def benchmark_files():

    files = {
        f"raw/{name}": (
            REFERENCE / "raw" / f"{name}.pkl"
        )
        for name in RAW_NAMES
    }

    files.update(
        {
            f"features/{name}": (
                REFERENCE / "features" / f"{name}.pkl"
            )
            for name in FEATURE_NAMES
        }
    )

    missing = [
        str(path)
        for path in files.values()
        if not path.is_file()
    ]

    assert not missing, (
        "Incomplete modern feature benchmarks: "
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
def cfg():

    return live_config(
        PATHS,
        live_year=2026,
    )


@pytest.fixture(scope="module")
def raw(benchmark_files):
    """Reconstruct RawTables using frozen raw data only."""

    tables = {
        name: pd.read_pickle(
            benchmark_files[f"raw/{name}"]
        )
        for name in RAW_NAMES
    }

    drivers = tables["drivers"]
    constructors = tables["constructors"]
    status = tables["status"]

    return RawTables(
        **tables,
        driver_ref=dict(
            zip(
                drivers["driverId"],
                drivers["driverRef"],
            )
        ),
        driver_id=dict(
            zip(
                drivers["driverRef"],
                drivers["driverId"],
            )
        ),
        constructor_ref=dict(
            zip(
                constructors["constructorId"],
                constructors["constructorRef"],
            )
        ),
        status_map=dict(
            zip(
                status["statusId"],
                status["status"],
            )
        ),
    )


@pytest.fixture(scope="module")
def raw_before(raw):

    return {
        name: getattr(raw, name).copy(deep=True)
        for name in RAW_NAMES
    }


@pytest.fixture(scope="module")
def lookups_before(raw):

    return {
        name: getattr(raw, name).copy()
        for name in LOOKUP_NAMES
    }


# ==========================================================
# Independent production feature reconstruction
# ==========================================================


def reconstruct(raw, cfg):
    """Build all modern features without frozen feature inputs."""

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected pickle read during reconstruction."
        ),
    ):

        base_pace = build_base_pace(
            raw,
            cfg,
        )

        base_quali = build_base_qualifying(
            raw,
            cfg,
        )

        familiarity = build_familiarity_model(
            raw
        )

        lookup = familiarity.build_lookup(
            base_pace,
            base_quali,
        )

        cov = lookup.driver_event_cov

        base_pace_before = base_pace.copy(deep=True)
        base_quali_before = base_quali.copy(deep=True)
        cov_before = cov.copy(deep=True)

        df_pace = attach_centered_familiarity(
            base_pace,
            cov,
            ["raceId"],
            label="Race pace",
        )

        df_quali = attach_centered_familiarity(
            base_quali,
            cov,
            ["raceId", "session"],
            label="Timed qualifying",
        )

        assert_exact(
            base_pace,
            base_pace_before,
        )

        assert_exact(
            base_quali,
            base_quali_before,
        )

        assert_exact(
            cov,
            cov_before,
        )

        pace_before = df_pace.copy(deep=True)
        quali_before = df_quali.copy(deep=True)

        modern = build_modern_observations(
            df_pace,
            df_quali,
        )

        assert_exact(
            df_pace,
            pace_before,
        )

        assert_exact(
            df_quali,
            quali_before,
        )

        assert_exact(
            cov,
            cov_before,
        )

    assert tuple(modern) == MODERN_NAMES

    return {
        "features": {
            "driver_event_cov": cov,
            "df_pace": df_pace,
            "df_quali": df_quali,
            **modern,
        },
        "base_pace": base_pace,
        "base_quali": base_quali,
        "familiarity": familiarity,
        "lookup": lookup,
    }


@pytest.fixture(scope="module")
def reconstructed(
    raw,
    cfg,
    raw_before,
    lookups_before,
):

    result = reconstruct(
        raw,
        cfg,
    )

    for name in RAW_NAMES:

        assert_exact(
            getattr(raw, name),
            raw_before[name],
        )

    for name in LOOKUP_NAMES:

        assert getattr(
            raw,
            name,
        ) == lookups_before[name]

    return result


@pytest.fixture(scope="module")
def features(reconstructed):

    return reconstructed["features"]


@pytest.fixture(scope="module")
def frozen(reconstructed, benchmark_files):
    """Read frozen references only after feature construction."""

    result = {}

    for name in FEATURE_NAMES:

        table = pd.read_pickle(
            benchmark_files[f"features/{name}"]
        )

        if name in MODERN_NAMES:

            table = table.drop(
                columns=INDEX_COLUMNS
            )

        result[name] = table

    return result


@pytest.fixture(scope="module")
def repeated(raw, cfg, reconstructed):

    return reconstruct(
        raw,
        cfg,
    )


# ==========================================================
# Exact joint feature equivalence
# ==========================================================


def test_feature_collection_names(features):

    assert tuple(features) == FEATURE_NAMES


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_exact_frozen_feature_equivalence(
    features,
    frozen,
    name,
):

    assert_exact(
        features[name],
        frozen[name],
    )


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_expected_feature_shape(features, name):

    assert features[name].shape == EXPECTED_SHAPES[name]


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_exact_feature_column_order(
    features,
    frozen,
    name,
):

    assert list(
        features[name].columns
    ) == list(
        frozen[name].columns
    )


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_exact_feature_dtypes(features, frozen, name):

    pd.testing.assert_series_equal(
        features[name].dtypes,
        frozen[name].dtypes,
        check_exact=True,
    )


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_exact_feature_index(features, frozen, name):

    pd.testing.assert_index_equal(
        features[name].index,
        frozen[name].index,
        exact=True,
    )


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_zero_numerical_difference(
    features,
    frozen,
    name,
):

    numeric = features[name].select_dtypes(
        include=[np.number]
    )

    for column in numeric.columns:

        np.testing.assert_array_equal(
            features[name][column].to_numpy(),
            frozen[name][column].to_numpy(),
        )


def test_foundational_feature_cell_count(features):

    assert sum(
        features[name].size
        for name in FOUNDATIONAL_NAMES
    ) == 407400


def test_modern_observation_cell_count(features):

    assert sum(
        features[name].size
        for name in MODERN_NAMES
    ) == 265606


def test_total_exact_feature_cells(features, frozen):

    for name in FEATURE_NAMES:

        assert_exact(
            features[name],
            frozen[name],
        )

    assert sum(
        table.size
        for table in features.values()
    ) == 673006


def test_total_modern_likelihood_rows(features):

    assert sum(
        len(features[name])
        for name in MODERN_NAMES
    ) == 25102


# ==========================================================
# Feature integrity
# ==========================================================


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_no_missing_feature_values(features, name):

    assert features[name].notna().all().all()


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_no_nonfinite_feature_values(features, name):

    numeric = features[name].select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_no_model_state_indices(features, name):

    assert set(INDEX_COLUMNS).isdisjoint(
        features[name].columns
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_driver_orientation(features, name):

    table = features[name]

    assert table["driverId_a"].lt(
        table["driverId_b"]
    ).all()


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_positive_weights(features, name):

    assert features[name]["weight"].gt(0.0).all()


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_unique_modern_observation_groups(features, name):

    table = features[name]

    keys = [
        "raceId",
        "year",
        "constructorId",
    ]

    if "session" in table.columns:

        keys.append("session")

    assert not table.duplicated(keys).any()


# ==========================================================
# Familiarity provenance
# ==========================================================


def test_exposure_context_count(reconstructed):

    assert len(
        reconstructed["familiarity"].contexts
    ) == 27609


def test_familiarity_source_row_count(reconstructed):

    assert (
        reconstructed["lookup"].n_source_rows
        == 60066
    )


def test_familiarity_canonical_context_count(reconstructed):

    assert (
        reconstructed["lookup"].n_unique_contexts
        == 27610
    )


def test_familiarity_multi_source_context_count(
    reconstructed,
):

    assert (
        reconstructed["lookup"].n_multi_source_contexts
        == 12183
    )


def test_familiarity_cross_source_consistency(
    reconstructed,
):

    assert reconstructed["lookup"].max_spread == 0.0


@pytest.mark.parametrize(
    "name,group_cols,expected_groups",
    [
        ("df_pace", ["raceId"], 587),
        ("df_quali", ["raceId", "session"], 1352),
    ],
)
def test_familiarity_centering(
    features,
    name,
    group_cols,
    expected_groups,
):

    means = features[name].groupby(
        group_cols
    )["tenure_c"].mean()

    assert len(means) == expected_groups

    assert means.abs().max() < 1e-12


@pytest.mark.parametrize(
    "name",
    ["df_pace", "df_quali"],
)
def test_canonical_familiarity_values(features, name):

    table = features[name]

    cov = features["driver_event_cov"]

    joined = table.merge(
        cov.rename(
            columns={
                "tenure_raw": "expected_tenure_raw",
            }
        ),
        on=[
            "raceId",
            "driverId",
        ],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    assert len(joined) == len(table)

    np.testing.assert_array_equal(
        joined["tenure_raw"].to_numpy(),
        joined["expected_tenure_raw"].to_numpy(),
    )


# ==========================================================
# Base observation preservation
# ==========================================================


@pytest.mark.parametrize(
    "base_name,feature_name",
    [
        ("base_pace", "df_pace"),
        ("base_quali", "df_quali"),
    ],
)
def test_base_observation_values_preserved(
    reconstructed,
    features,
    base_name,
    feature_name,
):

    actual = features[feature_name].drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )

    assert_exact(
        actual,
        reconstructed[base_name],
    )


# ==========================================================
# Historical and live coverage
# ==========================================================


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_historical_observation_counts(features, name):

    assert int(
        features[name]["year"].le(2025).sum()
    ) == EXPECTED_HISTORICAL[name]


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_live_observation_counts(features, name):

    assert int(
        features[name]["year"].eq(2026).sum()
    ) == EXPECTED_LIVE[name]


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_live_race_coverage(features, name):

    table = features[name]

    races = set(
        table.loc[
            table["year"].eq(2026),
            "raceId",
        ]
    )

    assert races == EXPECTED_LIVE_RACES


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_year_bounds(features, name):

    assert features[name]["year"].min() == 1996

    assert features[name]["year"].max() == 2026


# ==========================================================
# Independent observation arithmetic
# ==========================================================


def recover_individual_values(
    pairs,
    observations,
    y_column,
    weight_column,
    *,
    include_session=False,
):
    """Recover individual source observations by explicit joins."""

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
            y_column,
            "tenure_c",
            weight_column,
        ]
    ]

    joined = pairs.merge(
        source.rename(
            columns={
                "driverId": "driverId_a",
                y_column: "ya",
                "tenure_c": "ta",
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
                y_column: "yb",
                "tenure_c": "tb",
                weight_column: "wb",
            }
        ),
        on=keys + ["driverId_b"],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    assert len(joined) == len(pairs)

    columns = [
        "ya",
        "yb",
        "ta",
        "tb",
        "wa",
        "wb",
    ]

    assert joined[columns].notna().all().all()

    return joined


@pytest.fixture(scope="module")
def individual_values(features):

    result = {}

    for name in MODERN_NAMES:

        is_pace = name.startswith("pace_")

        result[name] = recover_individual_values(
            features[name],
            features[
                "df_pace"
                if is_pace
                else "df_quali"
            ],
            "y_pace"
            if is_pace
            else "y_quali",
            "pace_weight"
            if is_pace
            else "quali_weight",
            include_session=not is_pace,
        )

    return result


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_independent_performance_arithmetic(
    features,
    individual_values,
    name,
):

    source = individual_values[name]

    ya = source["ya"].to_numpy(dtype=float)
    yb = source["yb"].to_numpy(dtype=float)

    if name.endswith("contrast"):

        expected = ya - yb

    else:

        expected = 0.5 * (ya + yb)

    np.testing.assert_array_equal(
        features[name]["y"].to_numpy(),
        expected,
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_independent_familiarity_arithmetic(
    features,
    individual_values,
    name,
):

    source = individual_values[name]

    ta = source["ta"].to_numpy(dtype=float)
    tb = source["tb"].to_numpy(dtype=float)

    if name.endswith("contrast"):

        expected = ta - tb

        column = "tenure_diff"

    else:

        expected = 0.5 * (ta + tb)

        column = "tenure_mean"

    np.testing.assert_array_equal(
        features[name][column].to_numpy(),
        expected,
    )


@pytest.mark.parametrize(
    "name",
    ["pace_contrast", "pace_level"],
)
def test_independent_pace_harmonic_weights(
    features,
    individual_values,
    name,
):

    source = individual_values[name]

    wa = source["wa"].to_numpy(dtype=float)
    wb = source["wb"].to_numpy(dtype=float)

    expected = 2.0 / (
        1.0 / wa + 1.0 / wb
    )

    np.testing.assert_array_equal(
        features[name]["weight"].to_numpy(),
        expected,
    )


# ==========================================================
# Final observation weighting and Q1 filtering
# ==========================================================


def test_pace_contrast_level_weight_alignment(features):

    np.testing.assert_array_equal(
        features["pace_contrast"]["weight"].to_numpy(),
        features["pace_level"]["weight"].to_numpy(),
    )


def test_qualifying_inverse_common_session_weights(
    features,
):

    table = features["q_contrast"]

    counts = table.groupby(
        [
            "raceId",
            "constructorId",
        ]
    )["session"].transform("count").astype(float)

    np.testing.assert_array_equal(
        table["weight"].to_numpy(),
        (1.0 / counts).to_numpy(),
    )


def test_qualifying_unit_total_weights(features):

    totals = features["q_contrast"].groupby(
        [
            "raceId",
            "constructorId",
        ]
    )["weight"].sum()

    np.testing.assert_array_equal(
        totals.to_numpy(),
        np.ones(5159),
    )


def test_qualifying_session_distribution(features):

    counts = features["q_contrast"][
        "session"
    ].value_counts()

    assert counts.to_dict() == {
        "q1": 5159,
        "q2": 2787,
        "q3": 1481,
    }


def test_q1_level_only(features):

    assert features["q1_level"]["session"].eq(
        "q1"
    ).all()


def test_q1_level_unit_weights(features):

    assert features["q1_level"]["weight"].eq(
        1.0
    ).all()


def test_q1_level_filtered_index(features):

    contrast = features["q_contrast"]

    expected = contrast.loc[
        contrast["session"].eq("q1")
    ].index

    pd.testing.assert_index_equal(
        features["q1_level"].index,
        expected,
        exact=True,
    )

    assert not isinstance(
        features["q1_level"].index,
        pd.RangeIndex,
    )


def test_q1_level_pair_metadata(features):

    contrast = features["q_contrast"]

    columns = list(PAIR_COLUMNS) + ["session"]

    expected = contrast.loc[
        contrast["session"].eq("q1"),
        columns,
    ]

    assert_exact(
        features["q1_level"][columns],
        expected,
    )


# ==========================================================
# Complete deterministic reconstruction
# ==========================================================


@pytest.mark.parametrize("name", FEATURE_NAMES)
def test_exact_repeat_feature_reconstruction(
    features,
    repeated,
    name,
):

    assert_exact(
        repeated["features"][name],
        features[name],
    )


@pytest.mark.parametrize(
    "name",
    [
        "base_pace",
        "base_quali",
    ],
)
def test_exact_repeat_base_observations(
    reconstructed,
    repeated,
    name,
):

    assert_exact(
        repeated[name],
        reconstructed[name],
    )


@pytest.mark.parametrize(
    "name",
    [
        "source_union",
        "consistency",
    ],
)
def test_exact_repeat_familiarity_lookup(
    reconstructed,
    repeated,
    name,
):

    assert_exact(
        getattr(repeated["lookup"], name),
        getattr(reconstructed["lookup"], name),
    )


def test_exact_repeat_exposure_contexts(
    reconstructed,
    repeated,
):

    assert_exact(
        repeated["familiarity"].contexts,
        reconstructed["familiarity"].contexts,
    )


# ==========================================================
# Raw input and benchmark protection
# ==========================================================


@pytest.mark.parametrize("name", RAW_NAMES)
def test_raw_tables_unchanged(
    raw,
    raw_before,
    reconstructed,
    repeated,
    name,
):

    assert_exact(
        getattr(raw, name),
        raw_before[name],
    )


@pytest.mark.parametrize("name", LOOKUP_NAMES)
def test_lookup_dictionaries_unchanged(
    raw,
    lookups_before,
    reconstructed,
    repeated,
    name,
):

    assert getattr(
        raw,
        name,
    ) == lookups_before[name]


def test_all_benchmark_files_present(benchmark_files):

    assert len(benchmark_files) == 14

    assert all(
        path.is_file()
        for path in benchmark_files.values()
    )
