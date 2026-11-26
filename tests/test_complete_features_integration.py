"""Complete raw-only Round 21 feature reconstruction regression tests."""

from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pantheon.config import ProjectPaths, live_config
from pantheon.data.ergast import RawTables

from pantheon.features.familiarity import (
    build_familiarity_model,
    attach_centered_familiarity,
)

from pantheon.features.pace import build_base_pace
from pantheon.features.qualifying import build_base_qualifying
from pantheon.features.observations import build_modern_observations
from pantheon.features.historical import build_historical_rankings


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
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
    "hist_quali",
    "hist_race",
)

MODERN_LIKELIHOOD_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)

HISTORICAL_NAMES = (
    "hist_quali",
    "hist_race",
)

EXPECTED_SHAPES = {
    "driver_event_cov": (27610, 3),
    "df_pace": (11381, 10),
    "df_quali": (21076, 10),
    "pace_contrast": (5258, 10),
    "pace_level": (5258, 10),
    "q_contrast": (9427, 11),
    "q1_level": (5159, 11),
    "hist_quali": (5726, 10),
    "hist_race": (2490, 11),
}

INDEX_COLUMNS = {
    "pace_contrast": ["dy_a", "dy_b", "csy"],
    "pace_level": ["dy_a", "dy_b", "csy"],
    "q_contrast": ["dy_a", "dy_b", "csy"],
    "q1_level": ["dy_a", "dy_b", "csy"],
    "hist_quali": ["dy", "csy"],
    "hist_race": ["dy", "csy"],
}

FAMILIARITY_GROUPS = {
    "df_pace": ["raceId"],
    "df_quali": ["raceId", "session"],
    "hist_quali": ["raceId"],
    "hist_race": ["raceId"],
}

EXPECTED_GROUP_COUNTS = {
    "df_pace": 587,
    "df_quali": 1352,
    "hist_quali": 224,
    "hist_race": 205,
}

FILES = {
    f"raw/{name}": (
        REFERENCE / "raw" / f"{name}.pkl"
    )
    for name in RAW_NAMES
}

FILES.update(
    {
        f"features/{name}": (
            REFERENCE / "features" / f"{name}.pkl"
        )
        for name in FEATURE_NAMES
    }
)

pytestmark = pytest.mark.skipif(
    not REFERENCE.exists(),
    reason="Local Round 21 benchmarks are unavailable.",
)


# ==========================================================
# Helpers and fixtures
# ==========================================================


def assert_exact(actual, expected):

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


def file_hashes():

    return {
        name: sha256(path.read_bytes()).hexdigest()
        for name, path in FILES.items()
    }


@pytest.fixture(scope="module", autouse=True)
def protect_benchmarks():

    missing = [
        str(path)
        for path in FILES.values()
        if not path.is_file()
    ]

    assert not missing, (
        f"Incomplete Round 21 benchmark: {missing}"
    )

    before = file_hashes()

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError(
            "Unexpected network request."
        ),
    ):

        yield

    assert file_hashes() == before


@pytest.fixture(scope="module")
def cfg():

    return live_config(
        PATHS,
        live_year=2026,
    )


@pytest.fixture(scope="module")
def raw():

    tables = {
        name: pd.read_pickle(
            FILES[f"raw/{name}"]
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


# ==========================================================
# Complete raw-only feature reconstruction
# ==========================================================


def reconstruct(raw, cfg):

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

    pace_obs = familiarity.prepare(
        base_pace,
        label="Race pace",
    )

    quali_obs = familiarity.prepare(
        base_quali,
        label="Timed qualifying",
    )

    lookup = familiarity.build_lookup(
        pace_obs,
        quali_obs,
    )

    cov = lookup.driver_event_cov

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

    modern = build_modern_observations(
        df_pace,
        df_quali,
    )

    hist_quali, hist_race = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    features = {
        "driver_event_cov": cov,
        "df_pace": df_pace,
        "df_quali": df_quali,
        **modern,
        "hist_quali": hist_quali,
        "hist_race": hist_race,
    }

    return {
        "features": features,
        "base_pace": base_pace,
        "base_quali": base_quali,
        "familiarity": familiarity,
        "lookup": lookup,
    }


@pytest.fixture(scope="module")
def reconstruction(raw, cfg):

    raw_before = {
        name: getattr(raw, name).copy(deep=True)
        for name in RAW_NAMES
    }

    lookups_before = {
        name: getattr(raw, name).copy()
        for name in LOOKUP_NAMES
    }

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected pickle read during construction."
        ),
    ):

        result = reconstruct(
            raw,
            cfg,
        )

    result["raw_before"] = raw_before

    result["lookups_before"] = lookups_before

    return result


@pytest.fixture(scope="module")
def features(reconstruction):

    return reconstruction["features"]


@pytest.fixture(scope="module")
def references(reconstruction):

    # No frozen feature references are loaded until
    # the raw-only reconstruction has completed.

    result = {}

    for name in FEATURE_NAMES:

        frozen = pd.read_pickle(
            FILES[f"features/{name}"]
        )

        excluded = INDEX_COLUMNS.get(
            name,
            [],
        )

        if excluded:

            assert list(
                frozen.columns[-len(excluded):]
            ) == excluded

            for column in excluded:

                assert frozen[column].dtype == np.dtype(
                    "int64"
                )

            frozen = frozen.drop(
                columns=excluded
            )

        result[name] = frozen

    return result


# ==========================================================
# 1. Complete feature output contract
# ==========================================================


def test_complete_feature_names(features):

    assert tuple(features) == FEATURE_NAMES


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_complete_feature_shape(
    features,
    name,
):

    assert features[name].shape == (
        EXPECTED_SHAPES[name]
    )


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_complete_feature_type(
    features,
    name,
):

    assert isinstance(
        features[name],
        pd.DataFrame,
    )


# ==========================================================
# 2. Exact nine-table numerical equivalence
# ==========================================================


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_exact_feature_equivalence(
    features,
    references,
    name,
):

    assert_exact(
        features[name],
        references[name],
    )


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_exact_feature_dtypes(
    features,
    references,
    name,
):

    pd.testing.assert_series_equal(
        features[name].dtypes,
        references[name].dtypes,
    )


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_exact_feature_columns(
    features,
    references,
    name,
):

    pd.testing.assert_index_equal(
        features[name].columns,
        references[name].columns,
        exact=True,
    )


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_exact_feature_index(
    features,
    references,
    name,
):

    pd.testing.assert_index_equal(
        features[name].index,
        references[name].index,
        exact=True,
    )


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_no_missing_feature_values(
    features,
    name,
):

    assert features[name].notna().all().all()


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_finite_numeric_feature_values(
    features,
    name,
):

    numeric = features[name].select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_no_model_indices(
    features,
    name,
):

    forbidden = {
        "dy",
        "dy_a",
        "dy_b",
        "csy",
    }

    assert forbidden.isdisjoint(
        features[name].columns
    )


# ==========================================================
# 3. Aggregate feature accounting
# ==========================================================


def test_total_feature_rows(features):

    assert sum(
        len(table)
        for table in features.values()
    ) == 93385


def test_total_feature_cells(features):

    assert sum(
        table.size
        for table in features.values()
    ) == 757656


def test_total_modern_feature_cells(features):

    assert sum(
        table.size
        for name, table in features.items()
        if name not in HISTORICAL_NAMES
    ) == 673006


def test_total_historical_feature_cells(features):

    assert sum(
        features[name].size
        for name in HISTORICAL_NAMES
    ) == 84650


def test_deferred_model_index_cells(features):

    total = sum(
        len(features[name]) * len(columns)
        for name, columns in INDEX_COLUMNS.items()
    )

    assert total == 91738


def test_modern_likelihood_rows(features):

    assert sum(
        len(features[name])
        for name in MODERN_LIKELIHOOD_NAMES
    ) == 25102


def test_historical_ranking_rows(features):

    assert sum(
        len(features[name])
        for name in HISTORICAL_NAMES
    ) == 8216


def test_combined_likelihood_input_rows(features):

    names = (
        *MODERN_LIKELIHOOD_NAMES,
        *HISTORICAL_NAMES,
    )

    assert sum(
        len(features[name])
        for name in names
    ) == 33318


# ==========================================================
# 4. Canonical familiarity provenance
# ==========================================================


def test_exposure_context_count(reconstruction):

    assert len(
        reconstruction["familiarity"].contexts
    ) == 27609


def test_familiarity_source_row_count(reconstruction):

    assert (
        reconstruction["lookup"].n_source_rows
        == 60066
    )


def test_familiarity_unique_context_count(
    reconstruction,
):

    assert (
        reconstruction["lookup"].n_unique_contexts
        == 27610
    )


def test_familiarity_multi_source_context_count(
    reconstruction,
):

    assert (
        reconstruction["lookup"].n_multi_source_contexts
        == 12183
    )


def test_familiarity_cross_source_consistency(
    reconstruction,
):

    assert reconstruction["lookup"].max_spread == 0.0


def test_canonical_familiarity_unique_keys(features):

    cov = features["driver_event_cov"]

    assert not cov.duplicated(
        ["raceId", "driverId"]
    ).any()


def test_canonical_familiarity_lookup_identity(
    reconstruction,
    features,
):

    assert_exact(
        reconstruction["lookup"].driver_event_cov,
        features["driver_event_cov"],
    )


def test_observation_only_context(
    reconstruction,
    features,
):

    contexts = reconstruction["familiarity"].contexts

    cov = features["driver_event_cov"]

    exposure_keys = set(
        zip(
            contexts["raceId"],
            contexts["driverId"],
        )
    )

    canonical_keys = set(
        zip(
            cov["raceId"],
            cov["driverId"],
        )
    )

    assert exposure_keys.issubset(
        canonical_keys
    )

    assert canonical_keys - exposure_keys == {
        (1153, 840)
    }


def test_stroll_observation_only_qualifying(features):

    cov = features["driver_event_cov"]

    selected = cov.loc[
        cov["raceId"].eq(1153)
        & cov["driverId"].eq(840)
    ]

    assert len(selected) == 1

    assert float(
        selected.iloc[0]["tenure_raw"]
    ) == 0.99999931203146963

    quali = features["df_quali"]

    selected_quali = quali.loc[
        quali["raceId"].eq(1153)
        & quali["driverId"].eq(840)
    ]

    assert len(selected_quali) == 2

    pace = features["df_pace"]

    assert not (
        pace["raceId"].eq(1153)
        & pace["driverId"].eq(840)
    ).any()


# ==========================================================
# 5. Independent familiarity arithmetic
# ==========================================================


@pytest.mark.parametrize(
    "name",
    tuple(FAMILIARITY_GROUPS),
)
def test_raw_familiarity_arithmetic(
    features,
    name,
):

    table = features[name]

    cov = features["driver_event_cov"]

    lookup = cov.set_index(
        ["raceId", "driverId"]
    )["tenure_raw"]

    keys = pd.MultiIndex.from_frame(
        table[["raceId", "driverId"]]
    )

    expected = lookup.reindex(
        keys
    ).to_numpy()

    assert np.isfinite(expected).all()

    np.testing.assert_array_equal(
        table["tenure_raw"].to_numpy(),
        expected,
    )


@pytest.mark.parametrize(
    "name",
    tuple(FAMILIARITY_GROUPS),
)
def test_centred_familiarity_arithmetic(
    features,
    name,
):

    table = features[name]

    cov = features["driver_event_cov"]

    lookup = cov.set_index(
        ["raceId", "driverId"]
    )["tenure_raw"]

    keys = pd.MultiIndex.from_frame(
        table[["raceId", "driverId"]]
    )

    expected_raw = lookup.reindex(
        keys
    ).to_numpy()

    raw_series = pd.Series(
        expected_raw,
        index=table.index,
    )

    group_keys = [
        table[column]
        for column in FAMILIARITY_GROUPS[name]
    ]

    expected_centred = (
        raw_series
        - raw_series.groupby(
            group_keys
        ).transform("mean")
    )

    np.testing.assert_array_equal(
        table["tenure_c"].to_numpy(),
        expected_centred.to_numpy(),
    )


@pytest.mark.parametrize(
    "name",
    tuple(FAMILIARITY_GROUPS),
)
def test_familiarity_group_means(
    features,
    name,
):

    means = features[name].groupby(
        FAMILIARITY_GROUPS[name]
    )["tenure_c"].mean()

    assert means.abs().max() < 1e-12


@pytest.mark.parametrize(
    "name",
    tuple(FAMILIARITY_GROUPS),
)
def test_familiarity_group_counts(
    features,
    name,
):

    groups = features[name].groupby(
        FAMILIARITY_GROUPS[name]
    ).ngroups

    assert groups == EXPECTED_GROUP_COUNTS[name]


def test_total_familiarity_attachment_rows(features):

    assert sum(
        len(features[name])
        for name in FAMILIARITY_GROUPS
    ) == 40673


def test_total_familiarity_attachment_cells(features):

    assert sum(
        features[name][
            ["tenure_raw", "tenure_c"]
        ].size
        for name in FAMILIARITY_GROUPS
    ) == 81346


# ==========================================================
# 6. Historical population consistency
# ==========================================================


@pytest.fixture(scope="module")
def historical_overlap(features):

    columns = [
        "raceId",
        "driverId",
        "tenure_raw",
        "tenure_c",
    ]

    return features["hist_quali"][columns].merge(
        features["hist_race"][columns],
        on=["raceId", "driverId"],
        suffixes=("_q", "_r"),
        validate="one_to_one",
    )


def test_historical_shared_context_count(
    historical_overlap,
):

    assert len(historical_overlap) == 2490


def test_historical_shared_raw_familiarity(
    historical_overlap,
):

    np.testing.assert_array_equal(
        historical_overlap["tenure_raw_q"],
        historical_overlap["tenure_raw_r"],
    )


def test_historical_population_specific_centring(
    historical_overlap,
):

    difference = (
        historical_overlap["tenure_c_q"]
        - historical_overlap["tenure_c_r"]
    ).abs()

    assert difference.gt(1e-12).all()

    assert float(
        difference.max()
    ) == 0.32390535868869397


def test_historical_qualifying_only_contexts(
    features,
    historical_overlap,
):

    assert (
        len(features["hist_quali"])
        - len(historical_overlap)
    ) == 3236


# ==========================================================
# 7. Feature-layer boundary consistency
# ==========================================================


def test_base_pace_preserved(
    reconstruction,
    features,
):

    actual = features["df_pace"].drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )

    assert_exact(
        actual,
        reconstruction["base_pace"],
    )


def test_base_qualifying_preserved(
    reconstruction,
    features,
):

    actual = features["df_quali"].drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )

    assert_exact(
        actual,
        reconstruction["base_quali"],
    )


def test_modern_and_historical_year_partition(
    features,
):

    for name in (
        "df_pace",
        "df_quali",
        *MODERN_LIKELIHOOD_NAMES,
    ):

        assert features[name]["year"].between(
            1996,
            2026,
        ).all()

    for name in HISTORICAL_NAMES:

        assert features[name]["year"].between(
            1982,
            1995,
        ).all()


def test_modern_historical_race_disjointness(
    features,
):

    modern_races = set(
        features["df_pace"]["raceId"]
    ) | set(
        features["df_quali"]["raceId"]
    )

    historical_races = set(
        features["hist_quali"]["raceId"]
    ) | set(
        features["hist_race"]["raceId"]
    )

    assert modern_races.isdisjoint(
        historical_races
    )


@pytest.mark.parametrize(
    "name",
    (
        "df_pace",
        "df_quali",
        *MODERN_LIKELIHOOD_NAMES,
    ),
)
def test_modern_features_include_live_season(
    features,
    name,
):

    assert features[name]["year"].max() == 2026


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_historical_features_exclude_modern_seasons(
    features,
    name,
):

    assert features[name]["year"].max() == 1995


# ==========================================================
# 8. Complete deterministic repeat
# ==========================================================


@pytest.fixture(scope="module")
def repeated(
    raw,
    cfg,
    reconstruction,
):

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected pickle read during repeat."
        ),
    ):

        return reconstruct(
            raw,
            cfg,
        )


@pytest.mark.parametrize(
    "name",
    FEATURE_NAMES,
)
def test_complete_deterministic_repeat(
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
    (
        "base_pace",
        "base_quali",
    ),
)
def test_base_deterministic_repeat(
    reconstruction,
    repeated,
    name,
):

    assert_exact(
        repeated[name],
        reconstruction[name],
    )


def test_exposure_context_deterministic_repeat(
    reconstruction,
    repeated,
):

    assert_exact(
        repeated["familiarity"].contexts,
        reconstruction["familiarity"].contexts,
    )


def test_source_union_deterministic_repeat(
    reconstruction,
    repeated,
):

    assert_exact(
        repeated["lookup"].source_union,
        reconstruction["lookup"].source_union,
    )


def test_source_consistency_deterministic_repeat(
    reconstruction,
    repeated,
):

    assert_exact(
        repeated["lookup"].consistency,
        reconstruction["lookup"].consistency,
    )


# ==========================================================
# 9. Raw input protection
# ==========================================================


@pytest.mark.parametrize(
    "name",
    RAW_NAMES,
)
def test_raw_tables_unchanged(
    raw,
    reconstruction,
    repeated,
    name,
):

    assert_exact(
        getattr(raw, name),
        reconstruction["raw_before"][name],
    )


@pytest.mark.parametrize(
    "name",
    LOOKUP_NAMES,
)
def test_lookup_dictionaries_unchanged(
    raw,
    reconstruction,
    repeated,
    name,
):

    assert (
        getattr(raw, name)
        == reconstruction["lookups_before"][name]
    )
