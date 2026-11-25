from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pantheon.config import (
    ProjectPaths,
    historical_config,
    live_config,
)

from pantheon.data.ergast import load_raw_tables

from pantheon.features.familiarity import (
    attach_centered_familiarity,
    build_familiarity_model,
)

from pantheon.features.pace import (
    PACE_COLUMNS,
    build_base_pace,
    build_lap_relative_pace,
)


# ==========================================================
# Local benchmark configuration
# ==========================================================


PATHS = ProjectPaths.discover()

REFERENCE = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
    / "deterministic_inputs"
)

RAW_NAMES = [
    "races",
    "drivers",
    "results",
    "laps",
    "qualifying",
    "constructors",
    "status",
]

FEATURE_NAMES = [
    "driver_event_cov",
    "df_pace",
    "df_quali",
    "hist_quali",
    "hist_race",
]

LOOKUP_NAMES = [
    "driver_ref",
    "driver_id",
    "constructor_ref",
    "status_map",
]

REFERENCE_FILES = [
    REFERENCE / "raw" / f"{name}.pkl"
    for name in RAW_NAMES
] + [
    REFERENCE / "features" / f"{name}.pkl"
    for name in FEATURE_NAMES
]

TABLE_SPECS = [
    ("df_pace", ["raceId"], 11381, 587),
    ("df_quali", ["raceId", "session"], 21076, 1352),
    ("hist_quali", ["raceId"], 5726, 224),
    ("hist_race", ["raceId"], 2490, 205),
]


pytestmark = pytest.mark.skipif(
    not REFERENCE.exists(),
    reason="Local Round 21 deterministic benchmarks unavailable.",
)


# ==========================================================
# Shared assertion helper
# ==========================================================


def assert_exact_frame(actual, expected):

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_like=False,
    )


# ==========================================================
# Benchmark and network protection
# ==========================================================


@pytest.fixture(
    scope="module",
    autouse=True,
)
def protect_benchmarks():

    missing = [
        path
        for path in REFERENCE_FILES
        if not path.is_file()
    ]

    assert not missing, (
        "Incomplete local benchmark:\n"
        + "\n".join(str(path) for path in missing)
    )

    before = {
        path: sha256(path.read_bytes()).hexdigest()
        for path in REFERENCE_FILES
    }

    yield

    after = {
        path: sha256(path.read_bytes()).hexdigest()
        for path in REFERENCE_FILES
    }

    assert after == before


@pytest.fixture(
    scope="module",
    autouse=True,
)
def prohibit_network():

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError(
            "Unexpected network request during pace tests."
        ),
    ):

        yield


# ==========================================================
# Frozen raw inputs and reference features
# ==========================================================


@pytest.fixture(scope="module")
def cfg():

    return live_config(
        PATHS,
        live_year=2026,
    )


@pytest.fixture(scope="module")
def raw():

    tables = load_raw_tables(
        historical_config(PATHS)
    )

    for name in RAW_NAMES:

        setattr(
            tables,
            name,
            pd.read_pickle(
                REFERENCE / "raw" / f"{name}.pkl"
            ),
        )

    tables.driver_ref = dict(
        zip(
            tables.drivers["driverId"],
            tables.drivers["driverRef"],
        )
    )

    tables.driver_id = dict(
        zip(
            tables.drivers["driverRef"],
            tables.drivers["driverId"],
        )
    )

    tables.constructor_ref = dict(
        zip(
            tables.constructors["constructorId"],
            tables.constructors["constructorRef"],
        )
    )

    tables.status_map = dict(
        zip(
            tables.status["statusId"],
            tables.status["status"],
        )
    )

    return tables


@pytest.fixture(scope="module")
def reference_features():

    return {
        name: pd.read_pickle(
            REFERENCE / "features" / f"{name}.pkl"
        )
        for name in FEATURE_NAMES
    }


@pytest.fixture(scope="module")
def base_quali(reference_features):

    return reference_features["df_quali"].drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )


# ==========================================================
# Reconstructed production components
# ==========================================================


@pytest.fixture(scope="module")
def base_pace(raw, cfg):

    return build_base_pace(
        raw,
        cfg,
    )


@pytest.fixture(scope="module")
def familiarity(raw):

    return build_familiarity_model(
        raw
    )


@pytest.fixture(scope="module")
def familiarity_lookup(
    familiarity,
    base_pace,
    base_quali,
):

    return familiarity.build_lookup(
        base_pace,
        base_quali,
    )


@pytest.fixture(scope="module")
def canonical_cov(familiarity_lookup):

    return familiarity_lookup.driver_event_cov


@pytest.fixture(scope="module")
def complete_pace(
    raw,
    canonical_cov,
    cfg,
):

    return build_lap_relative_pace(
        raw,
        canonical_cov,
        cfg,
    )


# ==========================================================
# Base pace numerical equivalence
# ==========================================================


def test_r21_base_pace_shape(base_pace):

    assert base_pace.shape == (11381, 8)


def test_r21_base_pace_columns(base_pace):

    assert base_pace.columns.tolist() == list(
        PACE_COLUMNS
    )


def test_r21_base_pace_exact_equivalence(
    base_pace,
    reference_features,
):

    expected = reference_features["df_pace"][
        list(PACE_COLUMNS)
    ]

    assert_exact_frame(
        base_pace,
        expected,
    )


@pytest.mark.parametrize(
    "column",
    [
        "y_pace",
        "pace_weight",
        "n_comparable_laps",
    ],
)
def test_r21_base_pace_numeric_columns(
    base_pace,
    reference_features,
    column,
):

    np.testing.assert_array_equal(
        base_pace[column].to_numpy(),
        reference_features["df_pace"][
            column
        ].to_numpy(),
    )


# ==========================================================
# Reconstructed canonical familiarity
# ==========================================================


def test_r21_familiarity_configuration(familiarity):

    assert familiarity.specification == "memory_20gp"

    assert familiarity.half_life == 20.0

    assert familiarity.scale == 18.0


def test_r21_familiarity_exposure_contexts(familiarity):

    assert len(familiarity.contexts) == 27609


def test_r21_reconstructed_lookup_shape(canonical_cov):

    assert canonical_cov.shape == (27610, 3)


def test_r21_reconstructed_lookup_exact_equivalence(
    canonical_cov,
    reference_features,
):

    assert_exact_frame(
        canonical_cov,
        reference_features["driver_event_cov"],
    )


def test_r21_reconstructed_lookup_source_coverage(
    familiarity_lookup,
):

    assert familiarity_lookup.n_source_rows == 60066

    assert familiarity_lookup.n_unique_contexts == 27610

    assert familiarity_lookup.n_multi_source_contexts == 12183


def test_r21_reconstructed_lookup_source_consistency(
    familiarity_lookup,
):

    assert familiarity_lookup.max_spread == 0.0


# ==========================================================
# Complete pace numerical equivalence
# ==========================================================


def test_r21_complete_pace_shape(complete_pace):

    assert complete_pace.shape == (11381, 10)


def test_r21_complete_pace_columns(complete_pace):

    assert complete_pace.columns.tolist() == (
        list(PACE_COLUMNS)
        + ["tenure_raw", "tenure_c"]
    )


def test_r21_complete_pace_exact_equivalence(
    complete_pace,
    reference_features,
):

    assert_exact_frame(
        complete_pace,
        reference_features["df_pace"],
    )


@pytest.mark.parametrize(
    "column",
    [
        "y_pace",
        "pace_weight",
        "n_comparable_laps",
        "tenure_raw",
        "tenure_c",
    ],
)
def test_r21_complete_pace_numeric_columns(
    complete_pace,
    reference_features,
    column,
):

    np.testing.assert_array_equal(
        complete_pace[column].to_numpy(),
        reference_features["df_pace"][
            column
        ].to_numpy(),
    )


def test_r21_integrated_pace_composition(
    complete_pace,
    base_pace,
    canonical_cov,
):

    composed = attach_centered_familiarity(
        base_pace,
        canonical_cov,
        ["raceId"],
        label="Composed race pace",
    )

    assert_exact_frame(
        complete_pace,
        composed,
    )


# ==========================================================
# Production observation coverage
# ==========================================================


@pytest.mark.parametrize(
    "column,expected",
    [
        ("raceId", 587),
        ("driverId", 148),
        ("constructorId", 45),
    ],
)
def test_r21_pace_observation_coverage(
    complete_pace,
    column,
    expected,
):

    assert complete_pace[column].nunique() == expected


def test_r21_pace_season_boundaries(complete_pace):

    assert complete_pace["year"].min() == 1996

    assert complete_pace["year"].max() == 2026


def test_r21_pace_historical_live_coverage(complete_pace):

    assert complete_pace["year"].le(2025).sum() == 10949

    assert complete_pace["year"].eq(2026).sum() == 432


def test_r21_pace_unique_driver_race_keys(complete_pace):

    assert not complete_pace.duplicated(
        ["raceId", "driverId"]
    ).any()


def test_r21_pace_no_missing_values(complete_pace):

    assert complete_pace.notna().all().all()


def test_r21_pace_finite_numeric_values(complete_pace):

    numeric = complete_pace.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()


# ==========================================================
# Production feature invariants
# ==========================================================


def test_r21_pace_clipping_bounds(complete_pace):

    assert complete_pace["y_pace"].between(
        -4.0,
        4.0,
    ).all()


def test_r21_pace_clipping_counts(complete_pace):

    assert complete_pace["y_pace"].eq(-4.0).sum() == 207

    assert complete_pace["y_pace"].eq(4.0).sum() == 87


def test_r21_pace_reliability_bounds(complete_pace):

    assert complete_pace["pace_weight"].between(
        0.60,
        1.40,
    ).all()


def test_r21_pace_reliability_exact_formula(complete_pace):

    expected = np.clip(
        complete_pace[
            "n_comparable_laps"
        ].to_numpy(dtype=float) / 30.0,
        0.60,
        1.40,
    )

    np.testing.assert_array_equal(
        complete_pace["pace_weight"].to_numpy(),
        expected,
    )


def test_r21_pace_reliability_saturation_counts(
    complete_pace,
):

    weights = complete_pace["pace_weight"]

    assert weights.eq(0.60).sum() == 274

    assert weights.eq(1.40).sum() == 10037

    assert (
        weights.gt(0.60)
        & weights.lt(1.40)
    ).sum() == 1070


def test_r21_pace_minimum_comparable_laps(
    complete_pace,
    cfg,
):

    assert complete_pace[
        "n_comparable_laps"
    ].ge(
        cfg.min_clean_laps
    ).all()


def test_r21_pace_minimum_field_size(
    complete_pace,
    cfg,
):

    sizes = complete_pace.groupby(
        "raceId"
    ).size()

    assert sizes.ge(
        cfg.min_field_drivers
    ).all()


def test_r21_pace_raw_familiarity_bounds(complete_pace):

    assert complete_pace["tenure_raw"].between(
        0.0,
        1.0,
    ).all()


def test_r21_pace_familiarity_centering(complete_pace):

    means = complete_pace.groupby(
        "raceId"
    )["tenure_c"].mean()

    assert len(means) == 587

    assert means.abs().max() < 1.0e-12


# ==========================================================
# Shared familiarity attachment across all four tables
# ==========================================================


@pytest.mark.parametrize(
    "name,group_cols,expected_rows,expected_groups",
    TABLE_SPECS,
)
def test_r21_shared_centering_exact_equivalence(
    reference_features,
    canonical_cov,
    name,
    group_cols,
    expected_rows,
    expected_groups,
):

    frozen = reference_features[name]

    assert len(frozen) == expected_rows

    # Model indices belong to a downstream construction
    # stage, not the familiarity attachment operation.

    downstream_cols = [
        col
        for col in ["dy", "csy"]
        if col in frozen.columns
    ]

    expected_features = frozen.drop(
        columns=downstream_cols
    )

    base = expected_features.drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )

    actual = attach_centered_familiarity(
        base,
        canonical_cov,
        group_cols,
        label=name,
    )

    assert_exact_frame(
        actual,
        expected_features,
    )


@pytest.mark.parametrize(
    "name,group_cols,expected_rows,expected_groups",
    TABLE_SPECS,
)
def test_r21_shared_centering_group_means(
    reference_features,
    canonical_cov,
    name,
    group_cols,
    expected_rows,
    expected_groups,
):

    frozen = reference_features[name]

    base = frozen.drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )

    actual = attach_centered_familiarity(
        base,
        canonical_cov,
        group_cols,
        label=name,
    )

    means = actual.groupby(
        group_cols
    )["tenure_c"].mean()

    assert len(actual) == expected_rows

    assert len(means) == expected_groups

    assert means.abs().max() < 1.0e-12


@pytest.mark.parametrize(
    "name",
    [
        "hist_quali",
        "hist_race",
    ],
)
def test_r21_shared_centering_preserves_downstream_indices(
    reference_features,
    canonical_cov,
    name,
):

    frozen = reference_features[name]

    base = frozen.drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )

    actual = attach_centered_familiarity(
        base,
        canonical_cov,
        ["raceId"],
        label=name,
    )

    assert_exact_frame(
        actual[["dy", "csy"]],
        frozen[["dy", "csy"]],
    )

    assert_exact_frame(
        actual[frozen.columns],
        frozen,
    )


# ==========================================================
# Repeat-build determinism
# ==========================================================


def test_r21_integrated_pace_repeat_build(
    raw,
    canonical_cov,
    cfg,
    complete_pace,
):

    repeated = build_lap_relative_pace(
        raw,
        canonical_cov,
        cfg,
    )

    assert_exact_frame(
        repeated,
        complete_pace,
    )


# ==========================================================
# Integrated input mutation protection
# ==========================================================


def test_r21_integrated_pace_input_protection(
    raw,
    cfg,
    base_quali,
    reference_features,
):

    raw_before = {
        name: getattr(raw, name).copy(deep=True)
        for name in RAW_NAMES
    }

    lookups_before = {
        name: getattr(raw, name).copy()
        for name in LOOKUP_NAMES
    }

    quali_before = base_quali.copy(deep=True)

    reconstructed_base = build_base_pace(
        raw,
        cfg,
    )

    base_before = reconstructed_base.copy(
        deep=True
    )

    reconstructed_familiarity = (
        build_familiarity_model(raw)
    )

    reconstructed_lookup = (
        reconstructed_familiarity.build_lookup(
            reconstructed_base,
            base_quali,
        )
    )

    cov = reconstructed_lookup.driver_event_cov

    cov_before = cov.copy(deep=True)

    actual = build_lap_relative_pace(
        raw,
        cov,
        cfg,
    )

    assert_exact_frame(
        actual,
        reference_features["df_pace"],
    )

    for name in RAW_NAMES:

        assert_exact_frame(
            getattr(raw, name),
            raw_before[name],
        )

    for name in LOOKUP_NAMES:

        assert (
            getattr(raw, name)
            == lookups_before[name]
        )

    assert_exact_frame(
        reconstructed_base,
        base_before,
    )

    assert_exact_frame(
        base_quali,
        quali_before,
    )

    assert_exact_frame(
        cov,
        cov_before,
    )
