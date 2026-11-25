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
    build_familiarity_model,
    attach_centered_familiarity,
)

from pantheon.features.pace import (
    PACE_COLUMNS,
    build_base_pace,
)

from pantheon.features.qualifying import (
    QUALIFYING_COLUMNS,
    build_base_qualifying,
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

FEATURE_NAMES = (
    "driver_event_cov",
    "df_pace",
    "df_quali",
)

REFERENCE_FILES = [
    REFERENCE / "raw" / f"{name}.pkl"
    for name in RAW_NAMES
] + [
    REFERENCE / "features" / f"{name}.pkl"
    for name in FEATURE_NAMES
]

EXPECTED_SHAPES = {
    "driver_event_cov": (27610, 3),
    "df_pace": (11381, 10),
    "df_quali": (21076, 10),
}

KEYS = [
    "raceId",
    "driverId",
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
# Raw construction inputs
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


# ==========================================================
# Independent joint reconstruction
# ==========================================================


def reconstruct(raw, cfg):

    # Frozen feature tables must never be loaded
    # during foundational feature construction.

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected pickle load during reconstruction."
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

        df_pace = attach_centered_familiarity(
            base_pace,
            cov,
            ["raceId"],
            label="Joint race pace",
        )

        df_quali = attach_centered_familiarity(
            base_quali,
            cov,
            ["raceId", "session"],
            label="Joint timed qualifying",
        )

    return {
        "base_pace": base_pace,
        "base_quali": base_quali,
        "familiarity": familiarity,
        "lookup": lookup,
        "driver_event_cov": cov,
        "df_pace": df_pace,
        "df_quali": df_quali,
    }


@pytest.fixture(scope="module")
def reconstructed(raw, cfg):

    return reconstruct(
        raw,
        cfg,
    )


@pytest.fixture(scope="module")
def repeated(raw, cfg):

    return reconstruct(
        raw,
        cfg,
    )


@pytest.fixture(scope="module")
def frozen(reconstructed):

    # The explicit fixture dependency ensures
    # reconstruction finishes before frozen
    # feature references are loaded.

    return {
        name: pd.read_pickle(
            REFERENCE / "features" / f"{name}.pkl"
        )
        for name in FEATURE_NAMES
    }


# ==========================================================
# Exact production equivalence
# ==========================================================


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_foundational_feature_exact(
    reconstructed,
    frozen,
    name,
):

    assert_exact(
        reconstructed[name],
        frozen[name],
    )


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_foundational_feature_shape(
    reconstructed,
    name,
):

    assert (
        reconstructed[name].shape
        == EXPECTED_SHAPES[name]
    )


def test_total_exact_foundational_cells(
    reconstructed,
    frozen,
):

    total = 0

    for name in FEATURE_NAMES:

        assert_exact(
            reconstructed[name],
            frozen[name],
        )

        total += reconstructed[name].size

    assert total == 407400


@pytest.mark.parametrize(
    "base_name,complete_name,columns",
    [
        (
            "base_pace",
            "df_pace",
            PACE_COLUMNS,
        ),
        (
            "base_quali",
            "df_quali",
            QUALIFYING_COLUMNS,
        ),
    ],
)
def test_base_observation_equivalence(
    reconstructed,
    frozen,
    base_name,
    complete_name,
    columns,
):

    assert_exact(
        reconstructed[base_name],
        frozen[complete_name][list(columns)],
    )


# ==========================================================
# Locked familiarity configuration
# ==========================================================


def test_familiarity_specification(
    reconstructed,
):

    familiarity = reconstructed["familiarity"]

    assert familiarity.specification == "memory_20gp"

    assert familiarity.half_life == 20.0

    assert familiarity.scale == 18.0


def test_exposure_context_count(
    reconstructed,
):

    familiarity = reconstructed["familiarity"]

    assert len(familiarity.contexts) == 27609


@pytest.mark.parametrize(
    "attribute,expected",
    [
        ("n_source_rows", 60066),
        ("n_unique_contexts", 27610),
        ("n_multi_source_contexts", 12183),
        ("max_spread", 0.0),
    ],
)
def test_canonical_lookup_statistics(
    reconstructed,
    attribute,
    expected,
):

    lookup = reconstructed["lookup"]

    assert getattr(
        lookup,
        attribute,
    ) == expected


def test_canonical_lookup_unique_keys(
    reconstructed,
):

    cov = reconstructed["driver_event_cov"]

    assert not cov.duplicated(
        KEYS
    ).any()


def test_canonical_familiarity_bounds(
    reconstructed,
):

    cov = reconstructed["driver_event_cov"]

    assert cov["tenure_raw"].between(
        0.0,
        1.0,
    ).all()


# ==========================================================
# Cross-source observation coverage
# ==========================================================


@pytest.fixture(scope="module")
def source_overlap(reconstructed):

    pace = reconstructed["df_pace"]

    quali = reconstructed["df_quali"]

    pace_keys = pace[KEYS].drop_duplicates()

    quali_keys = quali[KEYS].drop_duplicates()

    return pace_keys.merge(
        quali_keys,
        on=KEYS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )


@pytest.mark.parametrize(
    "source,expected",
    [
        ("both", 9676),
        ("left_only", 1705),
        ("right_only", 803),
    ],
)
def test_observation_source_overlap(
    source_overlap,
    source,
    expected,
):

    assert source_overlap["_merge"].eq(
        source
    ).sum() == expected


def test_unique_pace_context_count(
    reconstructed,
):

    pace = reconstructed["df_pace"]

    assert len(
        pace[KEYS].drop_duplicates()
    ) == 11381


def test_unique_qualifying_context_count(
    reconstructed,
):

    quali = reconstructed["df_quali"]

    assert len(
        quali[KEYS].drop_duplicates()
    ) == 10479


def test_canonical_coverage_of_observations(
    reconstructed,
    source_overlap,
):

    cov = reconstructed["driver_event_cov"]

    observed = source_overlap[KEYS].merge(
        cov,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    assert len(observed) == 12184

    assert observed["tenure_raw"].notna().all()


# ==========================================================
# Observation-only familiarity context
# ==========================================================


def test_observation_only_context_preserved(
    reconstructed,
):

    familiarity = reconstructed["familiarity"]

    cov = reconstructed["driver_event_cov"]

    exposure_keys = (
        familiarity.contexts[KEYS]
        .drop_duplicates()
    )

    comparison = cov.merge(
        exposure_keys,
        on=KEYS,
        how="left",
        indicator=True,
        validate="one_to_one",
    )

    extra = comparison.loc[
        comparison["_merge"].eq("left_only")
    ]

    assert len(extra) == 1

    assert int(
        extra["raceId"].iloc[0]
    ) == 1153

    assert int(
        extra["driverId"].iloc[0]
    ) == 840


def test_observation_only_context_provenance(
    reconstructed,
):

    lookup = reconstructed["lookup"]

    sources = lookup.source_union.loc[
        lookup.source_union["raceId"].eq(1153)
        & lookup.source_union["driverId"].eq(840)
    ]

    assert len(sources) == 2

    assert set(
        sources["source_32h"]
    ) == {"quali_obs_32f2"}


def test_observation_only_context_in_qualifying(
    reconstructed,
):

    quali = reconstructed["df_quali"]

    stroll = quali.loc[
        quali["raceId"].eq(1153)
        & quali["driverId"].eq(840)
    ]

    assert len(stroll) == 2

    assert set(stroll["session"]) == {
        "q1",
        "q2",
    }


def test_observation_only_context_not_exposure(
    reconstructed,
):

    contexts = reconstructed[
        "familiarity"
    ].contexts

    mask = (
        contexts["raceId"].eq(1153)
        & contexts["driverId"].eq(840)
    )

    assert not mask.any()


# ==========================================================
# Cross-table familiarity consistency
# ==========================================================


def test_shared_pace_qualifying_familiarity(
    reconstructed,
):

    pace = reconstructed["df_pace"]

    quali = reconstructed["df_quali"]

    pace_values = pace[
        KEYS + ["tenure_raw"]
    ].rename(
        columns={
            "tenure_raw": "pace_familiarity"
        }
    )

    quali_values = quali[
        KEYS + ["tenure_raw"]
    ].drop_duplicates().rename(
        columns={
            "tenure_raw": "quali_familiarity"
        }
    )

    shared = pace_values.merge(
        quali_values,
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    assert len(shared) == 9676

    np.testing.assert_array_equal(
        shared["pace_familiarity"].to_numpy(),
        shared["quali_familiarity"].to_numpy(),
    )


@pytest.mark.parametrize(
    "name",
    ["df_pace", "df_quali"],
)
def test_observation_familiarity_matches_lookup(
    reconstructed,
    name,
):

    frame = reconstructed[name]

    cov = reconstructed["driver_event_cov"]

    merged = frame.merge(
        cov.rename(
            columns={
                "tenure_raw": "canonical_tenure_raw"
            }
        ),
        on=KEYS,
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


@pytest.mark.parametrize(
    "name,group_cols,n_groups",
    [
        (
            "df_pace",
            ["raceId"],
            587,
        ),
        (
            "df_quali",
            ["raceId", "session"],
            1352,
        ),
    ],
)
def test_observation_specific_centring(
    reconstructed,
    name,
    group_cols,
    n_groups,
):

    frame = reconstructed[name]

    expected = (
        frame["tenure_raw"]
        - frame.groupby(
            group_cols
        )["tenure_raw"].transform("mean")
    )

    np.testing.assert_array_equal(
        frame["tenure_c"].to_numpy(),
        expected.to_numpy(),
    )

    means = frame.groupby(
        group_cols
    )["tenure_c"].mean()

    assert len(means) == n_groups

    assert means.abs().max() < 1.0e-12


# ==========================================================
# Observation integrity and weighting
# ==========================================================


@pytest.mark.parametrize(
    "name",
    ["df_pace", "df_quali"],
)
def test_no_missing_observation_values(
    reconstructed,
    name,
):

    assert reconstructed[
        name
    ].notna().all().all()


@pytest.mark.parametrize(
    "name",
    ["df_pace", "df_quali"],
)
def test_no_nonfinite_observation_values(
    reconstructed,
    name,
):

    numeric = reconstructed[
        name
    ].select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()


@pytest.mark.parametrize(
    "name,keys",
    [
        (
            "df_pace",
            ["raceId", "driverId"],
        ),
        (
            "df_quali",
            ["raceId", "driverId", "session"],
        ),
    ],
)
def test_unique_observation_keys(
    reconstructed,
    name,
    keys,
):

    assert not reconstructed[
        name
    ].duplicated(keys).any()


@pytest.mark.parametrize(
    "name,score_col",
    [
        ("df_pace", "y_pace"),
        ("df_quali", "y_quali"),
    ],
)
def test_observation_score_bounds(
    reconstructed,
    name,
    score_col,
):

    assert reconstructed[name][
        score_col
    ].between(
        -4.0,
        4.0,
    ).all()


def test_pace_reliability_weights(
    reconstructed,
):

    pace = reconstructed["df_pace"]

    expected = np.clip(
        pace["n_comparable_laps"].to_numpy(
            dtype=float
        ) / 30.0,
        0.60,
        1.40,
    )

    np.testing.assert_array_equal(
        pace["pace_weight"].to_numpy(),
        expected,
    )


def test_qualifying_inverse_session_weights(
    reconstructed,
):

    quali = reconstructed["df_quali"]

    counts = quali.groupby(
        KEYS
    )["session"].transform("count").astype(float)

    expected = 1.0 / counts

    np.testing.assert_array_equal(
        quali["quali_weight"].to_numpy(),
        expected.to_numpy(),
    )


def test_qualifying_total_nominal_weights(
    reconstructed,
):

    quali = reconstructed["df_quali"]

    totals = quali.groupby(
        KEYS
    )["quali_weight"].sum()

    np.testing.assert_array_equal(
        totals.to_numpy(),
        np.ones(len(totals)),
    )


# ==========================================================
# Repeat-build determinism
# ==========================================================


@pytest.mark.parametrize(
    "name",
    [
        "base_pace",
        "base_quali",
        "driver_event_cov",
        "df_pace",
        "df_quali",
    ],
)
def test_repeat_build_exact(
    reconstructed,
    repeated,
    name,
):

    assert_exact(
        repeated[name],
        reconstructed[name],
    )


@pytest.mark.parametrize(
    "attribute",
    [
        "source_union",
        "consistency",
    ],
)
def test_repeat_lookup_audit_exact(
    reconstructed,
    repeated,
    attribute,
):

    assert_exact(
        getattr(
            repeated["lookup"],
            attribute,
        ),
        getattr(
            reconstructed["lookup"],
            attribute,
        ),
    )


@pytest.mark.parametrize(
    "attribute",
    [
        "race_order",
        "contexts",
        "constructor_lookup",
    ],
)
def test_repeat_familiarity_tables_exact(
    reconstructed,
    repeated,
    attribute,
):

    assert_exact(
        getattr(
            repeated["familiarity"],
            attribute,
        ),
        getattr(
            reconstructed["familiarity"],
            attribute,
        ),
    )


def test_repeat_exposure_history_exact(
    reconstructed,
    repeated,
):

    first = reconstructed[
        "familiarity"
    ].history

    second = repeated[
        "familiarity"
    ].history

    assert first.keys() == second.keys()

    for key in first:

        assert first[key].keys() == second[key].keys()

        for attribute in first[key]:

            np.testing.assert_array_equal(
                first[key][attribute],
                second[key][attribute],
            )


# ==========================================================
# Input mutation protection
# ==========================================================


def test_joint_reconstruction_preserves_raw(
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

    reconstruct(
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


def test_lookup_preserves_base_observations(
    reconstructed,
):

    familiarity = reconstructed["familiarity"]

    base_pace = reconstructed["base_pace"]

    base_quali = reconstructed["base_quali"]

    pace_before = base_pace.copy(deep=True)

    quali_before = base_quali.copy(deep=True)

    familiarity.build_lookup(
        base_pace,
        base_quali,
    )

    assert_exact(
        base_pace,
        pace_before,
    )

    assert_exact(
        base_quali,
        quali_before,
    )


@pytest.mark.parametrize(
    "base_name,group_cols",
    [
        (
            "base_pace",
            ["raceId"],
        ),
        (
            "base_quali",
            ["raceId", "session"],
        ),
    ],
)
def test_attachment_preserves_inputs(
    reconstructed,
    base_name,
    group_cols,
):

    base = reconstructed[base_name]

    cov = reconstructed["driver_event_cov"]

    base_before = base.copy(deep=True)

    cov_before = cov.copy(deep=True)

    attach_centered_familiarity(
        base,
        cov,
        group_cols,
        label="Joint input protection",
    )

    assert_exact(
        base,
        base_before,
    )

    assert_exact(
        cov,
        cov_before,
    )
