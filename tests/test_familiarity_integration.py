from copy import deepcopy
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from pantheon.config import (
    ProjectPaths,
    historical_config,
)

from pantheon.data.ergast import load_raw_tables

from pantheon.features.familiarity import (
    build_familiarity_model,
)


# ==========================================================
# Frozen Round 21 benchmark paths
# ==========================================================


PATHS = ProjectPaths.discover()

REFERENCE_ROOT = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
    / "deterministic_inputs"
)

REFERENCE_RAW = REFERENCE_ROOT / "raw"

REFERENCE_FEATURES = REFERENCE_ROOT / "features"

RAW_TABLE_NAMES = [
    "races",
    "drivers",
    "results",
    "laps",
    "qualifying",
    "constructors",
    "status",
]

REQUIRED_FILES = [
    REFERENCE_RAW / f"{name}.pkl"
    for name in RAW_TABLE_NAMES
] + [
    REFERENCE_FEATURES / "df_pace.pkl",
    REFERENCE_FEATURES / "df_quali.pkl",
    REFERENCE_FEATURES / "driver_event_cov.pkl",
]

pytestmark = pytest.mark.skipif(
    not all(path.is_file() for path in REQUIRED_FILES),
    reason="Local Round 21 familiarity benchmarks unavailable.",
)


# ==========================================================
# Shared integration fixtures
# ==========================================================


@pytest.fixture(scope="module", autouse=True)
def protect_reference_files():

    before = {
        path: sha256(path.read_bytes()).hexdigest()
        for path in REQUIRED_FILES
    }

    yield

    after = {
        path: sha256(path.read_bytes()).hexdigest()
        for path in REQUIRED_FILES
    }

    assert after == before


@pytest.fixture(scope="module")
def raw():

    raw = load_raw_tables(
        historical_config(PATHS)
    )

    for name in RAW_TABLE_NAMES:

        setattr(
            raw,
            name,
            pd.read_pickle(
                REFERENCE_RAW / f"{name}.pkl"
            ),
        )

    return raw


@pytest.fixture(scope="module")
def df_pace():

    return pd.read_pickle(
        REFERENCE_FEATURES / "df_pace.pkl"
    )


@pytest.fixture(scope="module")
def df_quali():

    return pd.read_pickle(
        REFERENCE_FEATURES / "df_quali.pkl"
    )


@pytest.fixture(scope="module")
def expected_cov():

    return pd.read_pickle(
        REFERENCE_FEATURES / "driver_event_cov.pkl"
    )


@pytest.fixture(scope="module")
def familiarity(raw):

    return build_familiarity_model(raw)


@pytest.fixture(scope="module")
def lookup(familiarity, df_pace, df_quali):

    return familiarity.build_lookup(
        df_pace,
        df_quali,
    )


# ==========================================================
# 1. Locked production specification
# ==========================================================


def test_production_specification(familiarity):

    assert familiarity.specification == "memory_20gp"

    assert familiarity.half_life == 20

    assert familiarity.scale == 18.0

    assert familiarity.familiarity_col == "memory_20gp_raw"


# ==========================================================
# 2. Global race chronology
# ==========================================================


def test_race_chronology_shape(familiarity):

    assert familiarity.race_order.shape == (1170, 5)


def test_race_chronology_ordinals(familiarity):

    order = familiarity.race_order

    assert order["raceId"].is_unique

    np.testing.assert_array_equal(
        order["race_ord"].to_numpy(),
        np.arange(1170),
    )


def test_race_chronology_sort_order(familiarity):

    order = familiarity.race_order

    expected = (
        order
        .sort_values(
            ["year", "round", "raceId"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        order,
        expected,
        check_exact=True,
    )


# ==========================================================
# 3. Exposure contexts
# ==========================================================


def test_exposure_context_shape(familiarity):

    assert familiarity.contexts.shape == (27609, 12)


def test_exposure_context_uniqueness(familiarity):

    assert not familiarity.contexts.duplicated(
        ["raceId", "driverId"]
    ).any()


def test_exposure_driver_coverage(familiarity):

    assert familiarity.contexts["driverId"].nunique() == 867


def test_exposure_lineage_coverage(familiarity):

    assert familiarity.contexts["lineage"].nunique() == 191


def test_manor_lineage_correction(familiarity):

    contexts = familiarity.contexts

    manor = contexts.loc[
        contexts["year"].eq(2015)
        & contexts["constructorRef"].isin(
            ["marussia", "manor_marussia", "manor"]
        )
    ]

    assert len(manor) == 36

    assert set(manor["lineage"]) == {
        "VIRGIN_MARUSSIA_MANOR",
    }


# ==========================================================
# 4. Exposure histories
# ==========================================================


def test_driver_lineage_history_count(familiarity):

    assert len(familiarity.history) == 2109


def test_total_exposure_count(familiarity):

    total = sum(
        len(entry["stock_after"])
        for entry in familiarity.history.values()
    )

    assert total == 27609


def test_exposure_history_invariants(familiarity):

    for entry in familiarity.history.values():

        ords = entry["race_ord"]

        stocks = entry["stock_after"]

        assert len(ords) == len(stocks)

        assert len(ords) > 0

        assert np.all(np.diff(ords) > 0)

        assert np.isfinite(stocks).all()

        assert stocks[0] == 1.0

        assert np.all(stocks >= 1.0)

        assert np.all(
            stocks <= np.arange(1, len(stocks) + 1)
        )


def test_maximum_exposure_stock(familiarity):

    maximum = max(
        entry["stock_after"].max()
        for entry in familiarity.history.values()
    )

    assert maximum == 240.72013098335105


def test_first_exposure_has_zero_familiarity(familiarity):

    for (driver_id, lineage), entry in familiarity.history.items():

        first_ord = int(entry["race_ord"][0])

        assert familiarity.query(
            driver_id,
            lineage,
            first_ord,
        ) == 0.0


# ==========================================================
# 5. Constructor metadata
# ==========================================================


def test_constructor_lookup(familiarity):

    assert familiarity.constructor_lookup.shape == (214, 2)

    assert familiarity.constructor_lookup[
        "constructorId"
    ].is_unique


# ==========================================================
# 6. Canonical familiarity source union
# ==========================================================


def test_source_union_row_count(lookup):

    assert lookup.n_source_rows == 60066


def test_source_union_provenance(lookup):

    assert lookup.source_union[
        "source_32h"
    ].value_counts().to_dict() == {
        "contexts_32f": 27609,
        "pace_obs_32f2": 11381,
        "quali_obs_32f2": 21076,
    }


def test_multi_source_context_count(lookup):

    assert lookup.n_multi_source_contexts == 12183


def test_exact_cross_source_consistency(lookup):

    assert lookup.max_spread == 0.0

    assert lookup.consistency["spread"].eq(0.0).all()


# ==========================================================
# 7. Canonical model-input table
# ==========================================================


def test_canonical_covariate_shape(lookup):

    assert lookup.driver_event_cov.shape == (27610, 3)

    assert lookup.n_unique_contexts == 27610


def test_canonical_covariate_columns(lookup):

    assert list(lookup.driver_event_cov.columns) == [
        "raceId",
        "driverId",
        "tenure_raw",
    ]


def test_canonical_covariate_uniqueness(lookup):

    assert not lookup.driver_event_cov.duplicated(
        ["raceId", "driverId"]
    ).any()


def test_canonical_covariate_validity(lookup):

    values = lookup.driver_event_cov["tenure_raw"]

    assert values.notna().all()

    assert np.isfinite(values).all()

    assert values.between(0.0, 1.0).all()


def test_frozen_covariate_identifier_equivalence(
    lookup,
    expected_cov,
):

    keys = ["raceId", "driverId"]

    pd.testing.assert_frame_equal(
        lookup.driver_event_cov[keys],
        expected_cov[keys],
        check_exact=True,
        check_dtype=True,
    )


def test_frozen_covariate_exact_equivalence(
    lookup,
    expected_cov,
):

    pd.testing.assert_frame_equal(
        lookup.driver_event_cov,
        expected_cov,
        check_exact=True,
        check_dtype=True,
        check_like=False,
    )


# ==========================================================
# 8. Observation-only familiarity recovery
# ==========================================================


def test_all_exposure_keys_retained(familiarity, lookup):

    keys = ["raceId", "driverId"]

    exposure_keys = set(
        familiarity.contexts[keys].itertuples(
            index=False,
            name=None,
        )
    )

    lookup_keys = set(
        lookup.driver_event_cov[keys].itertuples(
            index=False,
            name=None,
        )
    )

    assert exposure_keys.issubset(lookup_keys)

    assert lookup_keys - exposure_keys == {
        (1153, 840),
    }


def test_stroll_qualifying_only_recovery(lookup):

    cov = lookup.driver_event_cov

    stroll = cov.loc[
        cov["raceId"].eq(1153)
        & cov["driverId"].eq(840)
    ]

    assert len(stroll) == 1

    assert (
        stroll["tenure_raw"].iloc[0]
        == 0.99999931203146963
    )


def test_stroll_source_provenance(lookup):

    union = lookup.source_union

    stroll = union.loc[
        union["raceId"].eq(1153)
        & union["driverId"].eq(840)
    ]

    assert set(stroll["source_32h"]) == {
        "quali_obs_32f2",
    }


def test_stroll_does_not_create_exposure(familiarity):

    contexts = familiarity.contexts

    assert not (
        contexts["raceId"].eq(1153)
        & contexts["driverId"].eq(840)
    ).any()

    race_ord = int(
        familiarity.race_order.loc[
            familiarity.race_order["raceId"].eq(1153),
            "race_ord",
        ].iloc[0]
    )

    history = familiarity.history[
        (840, "SILVERSTONE")
    ]

    assert race_ord not in history["race_ord"]


# ==========================================================
# 9. Repeat-build determinism
# ==========================================================


def test_repeat_lookup_equivalence(
    familiarity,
    lookup,
    df_pace,
    df_quali,
):

    repeated = familiarity.build_lookup(
        df_pace,
        df_quali,
    )

    for name in [
        "driver_event_cov",
        "source_union",
        "consistency",
    ]:

        pd.testing.assert_frame_equal(
            getattr(repeated, name),
            getattr(lookup, name),
            check_exact=True,
            check_dtype=True,
        )


# ==========================================================
# 10. Input mutation protection
# ==========================================================


def test_raw_input_mutation_protection(raw):

    before = deepcopy(raw)

    build_familiarity_model(raw)

    for name in RAW_TABLE_NAMES:

        pd.testing.assert_frame_equal(
            getattr(raw, name),
            getattr(before, name),
            check_exact=True,
            check_dtype=True,
        )


def test_observation_input_mutation_protection(
    familiarity,
    df_pace,
    df_quali,
):

    pace_before = df_pace.copy(deep=True)

    quali_before = df_quali.copy(deep=True)

    familiarity.build_lookup(
        df_pace,
        df_quali,
    )

    pd.testing.assert_frame_equal(
        df_pace,
        pace_before,
        check_exact=True,
        check_dtype=True,
    )

    pd.testing.assert_frame_equal(
        df_quali,
        quali_before,
        check_exact=True,
        check_dtype=True,
    )
