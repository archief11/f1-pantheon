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
)

from pantheon.features.qualifying import (
    QUALIFYING_COLUMNS,
    build_base_qualifying,
    build_timed_qualifying,
)


# ==========================================================
# Benchmark configuration
# ==========================================================


PATHS = ProjectPaths.discover()

REFERENCE = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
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

REFERENCE_FILES = [
    REFERENCE / "raw" / f"{name}.pkl"
    for name in RAW_NAMES
] + [
    REFERENCE / "features" / "df_quali.pkl",
    REFERENCE / "features" / "driver_event_cov.pkl",
]

pytestmark = pytest.mark.skipif(
    not REFERENCE.is_dir(),
    reason="Local Round 21 benchmarks unavailable.",
)


def assert_exact(actual, expected):

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_like=False,
    )


# ==========================================================
# Benchmark protection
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
        f"Incomplete benchmark directory: {missing}"
    )

    before = {
        path: sha256(path.read_bytes()).hexdigest()
        for path in REFERENCE_FILES
    }

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError(
            "Unexpected network request."
        ),
    ):

        yield

    after = {
        path: sha256(path.read_bytes()).hexdigest()
        for path in REFERENCE_FILES
    }

    assert after == before


# ==========================================================
# Frozen inputs and reconstructed observations
# ==========================================================


@pytest.fixture(scope="module")
def cfg():

    return live_config(
        PATHS,
        live_year=2026,
    )


@pytest.fixture(scope="module")
def raw():

    result = load_raw_tables(
        historical_config(PATHS)
    )

    for name in RAW_NAMES:

        setattr(
            result,
            name,
            pd.read_pickle(
                REFERENCE / "raw" / f"{name}.pkl"
            ),
        )

    result.driver_ref = dict(
        zip(
            result.drivers["driverId"],
            result.drivers["driverRef"],
        )
    )

    result.driver_id = dict(
        zip(
            result.drivers["driverRef"],
            result.drivers["driverId"],
        )
    )

    result.constructor_ref = dict(
        zip(
            result.constructors["constructorId"],
            result.constructors["constructorRef"],
        )
    )

    result.status_map = dict(
        zip(
            result.status["statusId"],
            result.status["status"],
        )
    )

    return result


@pytest.fixture(scope="module")
def frozen_quali():

    return pd.read_pickle(
        REFERENCE / "features" / "df_quali.pkl"
    )


@pytest.fixture(scope="module")
def canonical_cov():

    return pd.read_pickle(
        REFERENCE / "features" / "driver_event_cov.pkl"
    )


@pytest.fixture(scope="module")
def base_quali(raw, cfg):

    return build_base_qualifying(
        raw,
        cfg,
    )


@pytest.fixture(scope="module")
def complete_quali(
    raw,
    canonical_cov,
    cfg,
):

    return build_timed_qualifying(
        raw,
        canonical_cov,
        cfg,
    )


# ==========================================================
# Exact production equivalence
# ==========================================================


def test_base_qualifying_exact(
    base_quali,
    frozen_quali,
):

    assert_exact(
        base_quali,
        frozen_quali[list(QUALIFYING_COLUMNS)],
    )


def test_complete_qualifying_exact(
    complete_quali,
    frozen_quali,
):

    assert_exact(
        complete_quali,
        frozen_quali,
    )


def test_explicit_composition_exact(
    base_quali,
    canonical_cov,
    complete_quali,
):

    composed = attach_centered_familiarity(
        base_quali,
        canonical_cov,
        ["raceId", "session"],
        label="Integration qualifying",
    )

    assert_exact(
        composed,
        complete_quali,
    )


def test_base_shape(base_quali):

    assert base_quali.shape == (21076, 8)


def test_complete_shape(complete_quali):

    assert complete_quali.shape == (21076, 10)


def test_base_column_order(base_quali):

    assert tuple(
        base_quali.columns
    ) == QUALIFYING_COLUMNS


def test_complete_column_order(complete_quali):

    assert complete_quali.columns.tolist() == (
        list(QUALIFYING_COLUMNS)
        + ["tenure_raw", "tenure_c"]
    )


@pytest.mark.parametrize(
    "column",
    [
        "raceId",
        "year",
        "session",
        "driverId",
        "driver",
        "constructorId",
        "y_quali",
        "quali_weight",
        "tenure_raw",
        "tenure_c",
    ],
)
def test_complete_column_exact(
    complete_quali,
    frozen_quali,
    column,
):

    pd.testing.assert_series_equal(
        complete_quali[column],
        frozen_quali[column],
        check_exact=True,
        check_dtype=True,
    )


# ==========================================================
# Observation coverage
# ==========================================================


@pytest.mark.parametrize(
    "column,expected",
    [
        ("raceId", 507),
        ("driverId", 147),
        ("constructorId", 45),
    ],
)
def test_unique_observation_coverage(
    complete_quali,
    column,
    expected,
):

    assert (
        complete_quali[column].nunique()
        == expected
    )


def test_season_bounds(complete_quali):

    assert complete_quali["year"].min() == 1996

    assert complete_quali["year"].max() == 2026


def test_historical_observation_count(
    complete_quali,
):

    assert complete_quali["year"].le(
        2025
    ).sum() == 20089


def test_live_observation_count(
    complete_quali,
):

    assert complete_quali["year"].eq(
        2026
    ).sum() == 987


@pytest.mark.parametrize(
    "session,total,historical,live",
    [
        ("q1", 10479, 10025, 454),
        ("q2", 6528, 6199, 329),
        ("q3", 4069, 3865, 204),
    ],
)
def test_session_coverage(
    complete_quali,
    session,
    total,
    historical,
    live,
):

    subset = complete_quali.loc[
        complete_quali["session"].eq(session)
    ]

    assert len(subset) == total

    assert subset["year"].le(
        2025
    ).sum() == historical

    assert subset["year"].eq(
        2026
    ).sum() == live


def test_unique_observation_keys(
    complete_quali,
):

    assert not complete_quali.duplicated(
        ["raceId", "driverId", "session"]
    ).any()


def test_no_missing_values(
    complete_quali,
):

    assert complete_quali.notna().all().all()


def test_no_nonfinite_numeric_values(
    complete_quali,
):

    numeric = complete_quali.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()


# ==========================================================
# Session field sizes
# ==========================================================


@pytest.mark.parametrize(
    "session,n_groups,minimum,maximum",
    [
        ("q1", 507, 16, 24),
        ("q2", 426, 10, 20),
        ("q3", 419, 6, 10),
    ],
)
def test_session_field_sizes(
    complete_quali,
    session,
    n_groups,
    minimum,
    maximum,
):

    subset = complete_quali.loc[
        complete_quali["session"].eq(session)
    ]

    sizes = subset.groupby(
        "raceId"
    ).size()

    assert len(sizes) == n_groups

    assert sizes.min() == minimum

    assert sizes.max() == maximum


def test_total_session_groups(
    complete_quali,
):

    groups = complete_quali.groupby(
        ["raceId", "session"]
    ).size()

    assert len(groups) == 1352


# ==========================================================
# Performance scores
# ==========================================================


def test_score_clipping_bounds(
    complete_quali,
):

    assert complete_quali["y_quali"].between(
        -4.0,
        4.0,
    ).all()


@pytest.mark.parametrize(
    "boundary,expected",
    [
        (-4.0, 379),
        (4.0, 109),
    ],
)
def test_clipped_observation_counts(
    complete_quali,
    boundary,
    expected,
):

    assert complete_quali["y_quali"].eq(
        boundary
    ).sum() == expected


def test_post_clipping_nonzero_session_means(
    complete_quali,
):

    means = complete_quali.groupby(
        ["raceId", "session"]
    )["y_quali"].mean()

    assert means.abs().gt(
        1.0e-10
    ).sum() == 272


def test_maximum_post_clipping_session_mean(
    complete_quali,
):

    means = complete_quali.groupby(
        ["raceId", "session"]
    )["y_quali"].mean()

    assert means.abs().max() == pytest.approx(
        3.5207280207988467,
        rel=0.0,
        abs=1.0e-14,
    )


# ==========================================================
# Qualifying observation weighting
# ==========================================================


def test_inverse_session_count_weights(
    complete_quali,
):

    counts = complete_quali.groupby(
        ["raceId", "driverId"]
    )["session"].transform("count").astype(float)

    expected = 1.0 / counts

    np.testing.assert_array_equal(
        complete_quali["quali_weight"].to_numpy(),
        expected.to_numpy(),
    )


def test_total_nominal_weight_per_driver_gp(
    complete_quali,
):

    totals = complete_quali.groupby(
        ["raceId", "driverId"]
    )["quali_weight"].sum()

    assert len(totals) == 10479

    np.testing.assert_array_equal(
        totals.to_numpy(),
        np.ones(len(totals)),
    )


@pytest.mark.parametrize(
    "n_sessions,expected",
    [
        (1, 3951),
        (2, 2459),
        (3, 4069),
    ],
)
def test_driver_gp_session_count_distribution(
    complete_quali,
    n_sessions,
    expected,
):

    counts = complete_quali.groupby(
        ["raceId", "driverId"]
    )["session"].count()

    assert counts.eq(
        n_sessions
    ).sum() == expected


@pytest.mark.parametrize(
    "weight,expected",
    [
        (1.0, 3951),
        (0.5, 4918),
        (1.0 / 3.0, 12207),
    ],
)
def test_observation_weight_distribution(
    complete_quali,
    weight,
    expected,
):

    assert complete_quali["quali_weight"].eq(
        weight
    ).sum() == expected


# ==========================================================
# Canonical familiarity
# ==========================================================


def test_canonical_raw_familiarity_exact(
    complete_quali,
    canonical_cov,
):

    merged = complete_quali.merge(
        canonical_cov.rename(
            columns={
                "tenure_raw": "canonical_tenure_raw"
            }
        ),
        on=["raceId", "driverId"],
        how="left",
        validate="many_to_one",
    )

    assert merged[
        "canonical_tenure_raw"
    ].notna().all()

    np.testing.assert_array_equal(
        merged["tenure_raw"].to_numpy(),
        merged["canonical_tenure_raw"].to_numpy(),
    )


def test_raw_familiarity_bounds(
    complete_quali,
):

    assert complete_quali["tenure_raw"].between(
        0.0,
        1.0,
    ).all()


def test_arithmetic_session_centring_exact(
    complete_quali,
):

    expected = (
        complete_quali["tenure_raw"]
        - complete_quali.groupby(
            ["raceId", "session"]
        )["tenure_raw"].transform("mean")
    )

    np.testing.assert_array_equal(
        complete_quali["tenure_c"].to_numpy(),
        expected.to_numpy(),
    )


@pytest.mark.parametrize(
    "session",
    ["q1", "q2", "q3"],
)
def test_centred_familiarity_session_means(
    complete_quali,
    session,
):

    subset = complete_quali.loc[
        complete_quali["session"].eq(session)
    ]

    means = subset.groupby(
        "raceId"
    )["tenure_c"].mean()

    assert means.abs().max() < 1.0e-12


def test_cross_session_raw_familiarity_consistency(
    complete_quali,
):

    groups = complete_quali.groupby(
        ["raceId", "driverId"]
    )["tenure_raw"]

    spread = groups.max() - groups.min()

    assert spread.eq(0.0).all()


def test_multi_session_driver_gp_count(
    complete_quali,
):

    counts = complete_quali.groupby(
        ["raceId", "driverId"]
    )["session"].count()

    assert counts.gt(1).sum() == 6528


def test_stroll_observation_only_context(
    complete_quali,
    canonical_cov,
):

    stroll = complete_quali.loc[
        complete_quali["raceId"].eq(1153)
        & complete_quali["driverId"].eq(840)
    ]

    assert len(stroll) == 2

    assert set(stroll["session"]) == {
        "q1",
        "q2",
    }

    expected = canonical_cov.loc[
        canonical_cov["raceId"].eq(1153)
        & canonical_cov["driverId"].eq(840),
        "tenure_raw",
    ]

    assert len(expected) == 1

    assert stroll["tenure_raw"].eq(
        expected.iloc[0]
    ).all()


# ==========================================================
# Determinism and input protection
# ==========================================================


def test_base_repeat_build_exact(
    raw,
    cfg,
    base_quali,
):

    repeated = build_base_qualifying(
        raw,
        cfg,
    )

    assert_exact(
        repeated,
        base_quali,
    )


def test_complete_repeat_build_exact(
    raw,
    cfg,
    canonical_cov,
    complete_quali,
):

    repeated = build_timed_qualifying(
        raw,
        canonical_cov,
        cfg,
    )

    assert_exact(
        repeated,
        complete_quali,
    )


def test_base_inputs_not_mutated(
    raw,
    cfg,
):

    before = {
        name: getattr(raw, name).copy(deep=True)
        for name in RAW_NAMES
    }

    lookups_before = {
        name: getattr(raw, name).copy()
        for name in LOOKUP_NAMES
    }

    build_base_qualifying(
        raw,
        cfg,
    )

    for name in RAW_NAMES:

        assert_exact(
            getattr(raw, name),
            before[name],
        )

    for name in LOOKUP_NAMES:

        assert (
            getattr(raw, name)
            == lookups_before[name]
        )


def test_complete_inputs_not_mutated(
    raw,
    cfg,
    canonical_cov,
):

    before = {
        name: getattr(raw, name).copy(deep=True)
        for name in RAW_NAMES
    }

    lookups_before = {
        name: getattr(raw, name).copy()
        for name in LOOKUP_NAMES
    }

    cov_before = canonical_cov.copy(deep=True)

    build_timed_qualifying(
        raw,
        canonical_cov,
        cfg,
    )

    for name in RAW_NAMES:

        assert_exact(
            getattr(raw, name),
            before[name],
        )

    for name in LOOKUP_NAMES:

        assert (
            getattr(raw, name)
            == lookups_before[name]
        )

    assert_exact(
        canonical_cov,
        cov_before,
    )


def test_explicit_composition_inputs_not_mutated(
    base_quali,
    canonical_cov,
):

    base_before = base_quali.copy(deep=True)

    cov_before = canonical_cov.copy(deep=True)

    attach_centered_familiarity(
        base_quali,
        canonical_cov,
        ["raceId", "session"],
        label="Input protection qualifying",
    )

    assert_exact(
        base_quali,
        base_before,
    )

    assert_exact(
        canonical_cov,
        cov_before,
    )
