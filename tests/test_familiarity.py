from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pantheon.features.familiarity import (
    LINEAGE_RULES,
    FAMILIARITY_CONSISTENCY_TOLERANCE,
    FamiliarityModel,
    FamiliarityLookup,
    lineage_from_ref_year,
    build_race_order,
    build_exposure_contexts,
    build_exposure_history,
    familiarity_before_observation,
    build_constructor_lookup,
    prepare_observations,
    build_familiarity_model,
    build_familiarity_lookup,
    attach_centered_familiarity,
)

# ==========================================================
# Synthetic fixtures
# ==========================================================

@pytest.fixture
def raw():

    return SimpleNamespace(
        races=pd.DataFrame(
            {
                "raceId": [103, 101, 102, 104, 105],
                "year": [2025, 2024, 2024, 2025, 2025],
                "round": [1, 1, 2, 2, 3],
                "name": ["C", "A", "B", "D", "E"],
            }
        ),
        drivers=pd.DataFrame(
            {
                "driverId": [1, 2],
                "driverRef": ["driver_a", "driver_b"],
            }
        ),
        constructors=pd.DataFrame(
            {
                "constructorId": [10, 11, 20],
                "constructorRef": ["sauber", "alfa", "ferrari"],
                "name": ["Sauber", "Alfa Romeo", "Ferrari"],
            }
        ),
        results=pd.DataFrame(
            {
                "raceId": [101, 102, 103, 105, 101],
                "driverId": [1, 1, 1, 1, 2],
                "constructorId": [10, 10, 10, 10, 20],
            }
        ),
    )

@pytest.fixture
def exposure_contexts():

    return pd.DataFrame(
        [
            (1, "TEAM_A", 0),
            (1, "TEAM_A", 1),
            (1, "TEAM_A", 2),
            (1, "TEAM_B", 3),
            (1, "TEAM_A", 23),
            (1, "TEAM_A", 64),
            (2, "TEAM_A", 23),
        ],
        columns=[
            "driverId",
            "lineage",
            "race_ord",
        ],
    )

@pytest.fixture
def history(exposure_contexts):

    return build_exposure_history(exposure_contexts)

@pytest.fixture
def familiarity(raw):

    return build_familiarity_model(raw)

def make_source(rows):

    return pd.DataFrame(
        rows,
        columns=[
            "raceId",
            "driverId",
            "memory_20gp_raw",
        ],
    )

@pytest.fixture
def sources():

    contexts = make_source([
        (100, 1, 0.75),
        (100, 2, 0.20),
    ])

    pace = make_source([
        (100, 1, 0.75 + 1.0e-12),
        (101, 3, 0.40),
    ])

    quali = make_source([
        (100, 1, 0.75),
        (101, 3, 0.40 + 1.0e-12),
        (102, 4, 0.60),
        (102, 4, 0.60),
    ])

    return contexts, pace, quali

# ==========================================================
# 1. Organisational lineage mapping
# ==========================================================

@pytest.mark.parametrize(
    "constructor_ref,year,expected",
    [
        ("toleman", 1981, "ENSTONE"),
        ("benetton", 2001, "ENSTONE"),
        ("renault", 2002, "ENSTONE"),
        ("lotus_f1", 2015, "ENSTONE"),
        ("alpine", 2026, "ENSTONE"),
        ("bar", 1999, "BRACKLEY"),
        ("honda", 2008, "BRACKLEY"),
        ("brawn", 2009, "BRACKLEY"),
        ("mercedes", 2010, "BRACKLEY"),
        ("jordan", 1991, "SILVERSTONE"),
        ("force_india", 2018, "SILVERSTONE"),
        ("racing_point", 2020, "SILVERSTONE"),
        ("aston_martin", 2025, "SILVERSTONE"),
        ("minardi", 2005, "FAENZA"),
        ("toro_rosso", 2006, "FAENZA"),
        ("alphatauri", 2023, "FAENZA"),
        ("rb", 2024, "FAENZA"),
        ("sauber", 2025, "HINWIL"),
        ("audi", 2026, "HINWIL"),
        ("virgin", 2010, "VIRGIN_MARUSSIA_MANOR"),
        ("marussia", 2015, "VIRGIN_MARUSSIA_MANOR"),
        ("manor_marussia", 2015, "VIRGIN_MARUSSIA_MANOR"),
        ("manor", 2015, "VIRGIN_MARUSSIA_MANOR"),
        ("manor", 2016, "VIRGIN_MARUSSIA_MANOR"),
        ("manor", 2014, "LITERAL::manor"),
        ("manor", 2017, "LITERAL::manor"),
        ("audi", 2025, "LITERAL::audi"),
        ("ferrari", 2025, "LITERAL::ferrari"),
        ("unknown_team", 2026, "LITERAL::unknown_team"),
    ],
)
def test_lineage_mapping(constructor_ref, year, expected):

    assert lineage_from_ref_year(
        constructor_ref,
        year,
    ) == expected

def test_lineage_rule_count():

    assert len(LINEAGE_RULES) == 45

# ==========================================================
# 2. Race chronology
# ==========================================================

def test_race_order_chronological(raw):

    actual = build_race_order(raw)

    assert actual["raceId"].tolist() == [
        101, 102, 103, 104, 105,
    ]

    assert actual["race_ord"].tolist() == [
        0, 1, 2, 3, 4,
    ]

def test_race_order_duplicate_collapse(raw):

    raw.races = pd.concat(
        [raw.races, raw.races.iloc[[0]]],
        ignore_index=True,
    )

    actual = build_race_order(raw)

    assert len(actual) == 5

    assert actual["raceId"].is_unique

def test_race_order_input_unchanged(raw):

    before = raw.races.copy(deep=True)

    build_race_order(raw)

    pd.testing.assert_frame_equal(
        raw.races,
        before,
        check_exact=True,
    )

# ==========================================================
# 3. Exposure context construction
# ==========================================================

def test_exposure_context_keys(raw):

    contexts = build_exposure_contexts(
        raw,
        build_race_order(raw),
    )

    assert len(contexts) == 5

    assert not contexts.duplicated(
        ["raceId", "driverId"]
    ).any()

def test_exposure_context_lineage(raw):

    contexts = build_exposure_contexts(
        raw,
        build_race_order(raw),
    )

    assert set(
        contexts.loc[
            contexts["driverId"].eq(1),
            "lineage",
        ]
    ) == {"HINWIL"}

def test_exposure_context_duplicate_collapse(raw):

    raw.results = pd.concat(
        [raw.results, raw.results.iloc[[0]]],
        ignore_index=True,
    )

    contexts = build_exposure_contexts(
        raw,
        build_race_order(raw),
    )

    assert len(contexts) == 5

def test_exposure_context_ambiguous_lineage(raw):

    conflicting = pd.DataFrame(
        {
            "raceId": [101],
            "driverId": [1],
            "constructorId": [20],
        }
    )

    raw.results = pd.concat(
        [raw.results, conflicting],
        ignore_index=True,
    )

    with pytest.raises(RuntimeError):

        build_exposure_contexts(
            raw,
            build_race_order(raw),
        )

def test_exposure_context_input_unchanged(raw):

    before = raw.results.copy(deep=True)

    build_exposure_contexts(
        raw,
        build_race_order(raw),
    )

    pd.testing.assert_frame_equal(
        raw.results,
        before,
        check_exact=True,
    )

# ==========================================================
# 4. Exponential familiarity history
# ==========================================================

def test_exposure_history_accumulation(history):

    np.testing.assert_array_equal(
        history[(1, "TEAM_A")]["stock_after"],
        np.array([1.0, 2.0, 3.0, 2.5, 1.625]),
    )

def test_exposure_history_ordinals(history):

    np.testing.assert_array_equal(
        history[(1, "TEAM_A")]["race_ord"],
        np.array([0, 1, 2, 23, 64]),
    )

def test_independent_organisational_history(history):

    np.testing.assert_array_equal(
        history[(1, "TEAM_B")]["stock_after"],
        np.array([1.0]),
    )

def test_independent_driver_history(history):

    np.testing.assert_array_equal(
        history[(2, "TEAM_A")]["stock_after"],
        np.array([1.0]),
    )

@pytest.mark.parametrize(
    "half_life",
    [10.0, 20.0, 40.0],
)
def test_alternative_half_lives(half_life):

    contexts = pd.DataFrame(
        [
            (1, "TEAM_A", 0),
            (1, "TEAM_A", int(half_life) + 1),
        ],
        columns=[
            "driverId",
            "lineage",
            "race_ord",
        ],
    )

    actual = build_exposure_history(
        contexts,
        half_life=half_life,
    )

    np.testing.assert_array_equal(
        actual[(1, "TEAM_A")]["stock_after"],
        np.array([1.0, 1.5]),
    )

@pytest.mark.parametrize(
    "half_life",
    [0.0, -1.0, np.nan, np.inf, -np.inf],
)
def test_invalid_half_life(exposure_contexts, half_life):

    with pytest.raises(ValueError):

        build_exposure_history(
            exposure_contexts,
            half_life=half_life,
        )

def test_history_order_independence(exposure_contexts, history):

    shuffled = exposure_contexts.sample(
        frac=1.0,
        random_state=42,
    )

    actual = build_exposure_history(shuffled)

    assert set(actual) == set(history)

    for key in history:

        np.testing.assert_array_equal(
            actual[key]["race_ord"],
            history[key]["race_ord"],
        )

        np.testing.assert_array_equal(
            actual[key]["stock_after"],
            history[key]["stock_after"],
        )

def test_empty_exposure_history(exposure_contexts):

    assert build_exposure_history(
        exposure_contexts.iloc[0:0]
    ) == {}

def test_history_input_unchanged(exposure_contexts):

    before = exposure_contexts.copy(deep=True)

    build_exposure_history(exposure_contexts)

    pd.testing.assert_frame_equal(
        exposure_contexts,
        before,
        check_exact=True,
    )

# ==========================================================
# 5. Pre-observation familiarity queries
# ==========================================================

@pytest.mark.parametrize(
    "driver_id,lineage,race_ord,stock",
    [
        (1, "TEAM_A", -1, 0.0),
        (1, "TEAM_A", 0, 0.0),
        (1, "TEAM_A", 1, 1.0),
        (1, "TEAM_A", 2, 2.0),
        (1, "TEAM_A", 3, 3.0),
        (1, "TEAM_A", 23, 1.5),
        (1, "TEAM_A", 24, 2.5),
        (1, "TEAM_A", 64, 0.625),
        (1, "TEAM_A", 65, 1.625),
        (1, "TEAM_B", 3, 0.0),
        (1, "TEAM_B", 4, 1.0),
        (2, "TEAM_A", 23, 0.0),
        (999, "TEAM_A", 100, 0.0),
        (1, "UNKNOWN", 100, 0.0),
    ],
)
def test_pre_observation_query(
    history,
    driver_id,
    lineage,
    race_ord,
    stock,
):

    actual = familiarity_before_observation(
        history,
        driver_id,
        lineage,
        race_ord,
    )

    expected = float(
        np.tanh(stock / 18.0)
    )

    assert actual == expected

def test_empty_history_query():

    assert familiarity_before_observation(
        {},
        1,
        "TEAM_A",
        100,
    ) == 0.0

def test_no_future_information_leakage(
    exposure_contexts,
    history,
):

    for race_ord in range(71):

        truncated = build_exposure_history(
            exposure_contexts.loc[
                exposure_contexts["race_ord"].lt(race_ord)
            ]
        )

        for driver_id, lineage in [
            (1, "TEAM_A"),
            (1, "TEAM_B"),
            (2, "TEAM_A"),
        ]:

            actual = familiarity_before_observation(
                history,
                driver_id,
                lineage,
                race_ord,
            )

            expected = familiarity_before_observation(
                truncated,
                driver_id,
                lineage,
                race_ord,
            )

            assert actual == expected

# ==========================================================
# 6. Constructor lookup
# ==========================================================

def test_constructor_lookup(raw):

    actual = build_constructor_lookup(raw)

    expected = raw.constructors[
        ["constructorId", "constructorRef"]
    ]

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )

def test_constructor_lookup_duplicate_collapse(raw):

    raw.constructors = pd.concat(
        [
            raw.constructors,
            raw.constructors.iloc[[0]],
        ],
        ignore_index=True,
    )

    actual = build_constructor_lookup(raw)

    assert len(actual) == 3

    assert actual["constructorId"].is_unique

# ==========================================================
# 7. Observation-safe attachment
# ==========================================================

def test_observation_without_result_context(familiarity):

    observation = pd.DataFrame(
        {
            "raceId": [104],
            "driverId": [1],
            "constructorId": [10],
        }
    )

    actual = familiarity.prepare(
        observation,
        label="qualifying_only",
    )

    assert len(actual) == 1

    assert actual["race_ord"].iloc[0] == 3

    assert actual["lineage_32f2"].iloc[0] == "HINWIL"

    assert actual["memory_20gp_raw"].iloc[0] == float(
        np.tanh(3.0 / 18.0)
    )

def test_observation_year_fallback(familiarity, raw):

    observations = raw.results.assign(
        year=np.nan
    )

    actual = familiarity.prepare(
        observations,
        label="year_fallback",
    )

    assert actual["year"].notna().all()

    assert actual["year"].tolist() == [
        2024, 2024, 2025, 2025, 2024,
    ]

def test_stale_helper_columns(familiarity, raw):

    expected = familiarity.prepare(
        raw.results,
        label="baseline",
    )

    stale = raw.results.assign(
        race_ord=-999,
        _year_lookup=-999,
        constructorRef_32f2="STALE",
        lineage_32f2="STALE",
    )

    actual = familiarity.prepare(
        stale,
        label="stale",
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )

@pytest.mark.parametrize(
    "column,message",
    [
        ("raceId", "missing race_ord"),
        ("constructorId", "constructorRef lookup failed"),
    ],
)
def test_missing_observation_metadata(
    familiarity,
    raw,
    column,
    message,
):

    invalid = raw.results.copy()

    invalid[column] = -999

    with pytest.raises(RuntimeError, match=message):

        familiarity.prepare(
            invalid,
            label="invalid",
        )

def test_empty_observation_table(familiarity, raw):

    actual = familiarity.prepare(
        raw.results.iloc[0:0],
        label="empty",
    )

    assert actual.empty

    assert actual["memory_20gp_raw"].dtype == np.float64

def test_observation_input_unchanged(familiarity, raw):

    before = raw.results.copy(deep=True)

    familiarity.prepare(
        raw.results,
        label="mutation",
    )

    pd.testing.assert_frame_equal(
        raw.results,
        before,
        check_exact=True,
    )

def test_repeated_observation_preparation(familiarity, raw):

    first = familiarity.prepare(
        raw.results,
        label="first",
    )

    second = familiarity.prepare(
        first,
        label="second",
    )

    pd.testing.assert_frame_equal(
        second[first.columns],
        first,
        check_exact=True,
    )

# ==========================================================
# 8. Locked production interface
# ==========================================================

def test_production_specification(familiarity):

    assert isinstance(
        familiarity,
        FamiliarityModel,
    )

    assert familiarity.specification == "memory_20gp"

    assert familiarity.half_life == 20

    assert familiarity.scale == 18.0

    assert familiarity.familiarity_col == "memory_20gp_raw"

@pytest.mark.parametrize(
    "name,value",
    [
        ("specification", "memory_10gp"),
        ("half_life", 10.0),
        ("scale", 36.0),
    ],
)
def test_production_configuration_locked(
    familiarity,
    name,
    value,
):

    with pytest.raises(FrozenInstanceError):

        setattr(
            familiarity,
            name,
            value,
        )

def test_builder_rejects_half_life_override(raw):

    with pytest.raises(TypeError):

        build_familiarity_model(
            raw,
            half_life=10.0,
        )

def test_query_rejects_half_life_override(familiarity):

    with pytest.raises(TypeError):

        familiarity.query(
            1,
            "HINWIL",
            3,
            half_life=10.0,
        )

def test_prepare_rejects_half_life_override(
    familiarity,
    raw,
):

    with pytest.raises(TypeError):

        familiarity.prepare(
            raw.results,
            label="invalid",
            half_life=10.0,
        )

def test_prepare_rejects_column_override(
    familiarity,
    raw,
):

    with pytest.raises(TypeError):

        familiarity.prepare(
            raw.results,
            label="invalid",
            familiarity_col="memory_10gp_raw",
        )

def test_production_query_equivalence(familiarity):

    actual = familiarity.query(
        1,
        "HINWIL",
        3,
    )

    expected = familiarity_before_observation(
        familiarity.history,
        1,
        "HINWIL",
        3,
    )

    assert actual == expected

def test_production_repeat_build(raw, familiarity):

    repeated = build_familiarity_model(raw)

    for name in [
        "race_order",
        "contexts",
        "constructor_lookup",
    ]:

        pd.testing.assert_frame_equal(
            getattr(repeated, name),
            getattr(familiarity, name),
            check_exact=True,
        )

    assert list(repeated.history) == list(familiarity.history)

    for key in familiarity.history:

        for name in ["race_ord", "stock_after"]:

            np.testing.assert_array_equal(
                repeated.history[key][name],
                familiarity.history[key][name],
            )

# ==========================================================
# 9. Canonical familiarity lookup
# ==========================================================

def test_lookup_tolerance():

    assert FAMILIARITY_CONSISTENCY_TOLERANCE == 1.0e-10

def test_lookup_source_priority(sources):

    lookup = build_familiarity_lookup(*sources)

    expected = pd.DataFrame(
        [
            (100, 1, 0.75),
            (100, 2, 0.20),
            (101, 3, 0.40),
            (102, 4, 0.60),
        ],
        columns=[
            "raceId",
            "driverId",
            "tenure_raw",
        ],
    )

    pd.testing.assert_frame_equal(
        lookup.driver_event_cov,
        expected,
        check_exact=True,
    )

def test_lookup_audit_properties(sources):

    lookup = build_familiarity_lookup(*sources)

    assert isinstance(
        lookup,
        FamiliarityLookup,
    )

    assert lookup.n_source_rows == 8

    assert lookup.n_unique_contexts == 4

    assert lookup.n_multi_source_contexts == 2

    assert (
        0.0
        < lookup.max_spread
        <= FAMILIARITY_CONSISTENCY_TOLERANCE
    )

def test_lookup_source_provenance(sources):

    lookup = build_familiarity_lookup(*sources)

    assert lookup.source_union[
        "source_32h"
    ].value_counts().to_dict() == {
        "contexts_32f": 2,
        "pace_obs_32f2": 2,
        "quali_obs_32f2": 4,
    }

@pytest.mark.parametrize(
    "rows,message",
    [
        (
            [(100, 1, 0.90)],
            "sources disagree",
        ),
        (
            [(200, 5, 0.20), (200, 5, 0.30)],
            "sources disagree",
        ),
        (
            [(100, 1, np.nan)],
            "Missing familiarity",
        ),
        (
            [(100, 1, np.inf)],
            "Non-finite familiarity",
        ),
        (
            [(100, 1, -np.inf)],
            "Non-finite familiarity",
        ),
        (
            [(100, 1, "invalid")],
            "Missing familiarity",
        ),
        (
            [(np.nan, 1, 0.75)],
            "Missing driver/GP identifiers",
        ),
    ],
)
def test_lookup_invalid_sources(sources, rows, message):

    contexts, _, quali = sources

    with pytest.raises(RuntimeError, match=message):

        build_familiarity_lookup(
            contexts,
            make_source(rows),
            quali,
        )

def test_lookup_missing_required_column(sources):

    contexts, pace, quali = sources

    invalid = pace.drop(
        columns=["memory_20gp_raw"]
    )

    with pytest.raises(
        RuntimeError,
        match="missing required columns",
    ):

        build_familiarity_lookup(
            contexts,
            invalid,
            quali,
        )

def test_lookup_input_unchanged(sources):

    before = [
        df.copy(deep=True)
        for df in sources
    ]

    build_familiarity_lookup(*sources)

    for actual, expected in zip(sources, before):

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_exact=True,
        )

def test_integrated_observation_only_lookup(
    familiarity,
    raw,
):

    pace = raw.results.copy()

    quali = pd.DataFrame(
        {
            "raceId": [104],
            "driverId": [1],
            "constructorId": [10],
        }
    )

    lookup = familiarity.build_lookup(
        pace,
        quali,
    )

    assert lookup.n_unique_contexts == 6

    assert len(familiarity.contexts) == 5

    recovered = lookup.driver_event_cov.loc[
        lookup.driver_event_cov["raceId"].eq(104)
        & lookup.driver_event_cov["driverId"].eq(1)
    ]

    assert len(recovered) == 1

    assert recovered["tenure_raw"].iloc[0] == float(
        np.tanh(3.0 / 18.0)
    )

    assert sum(
        len(entry["race_ord"])
        for entry in familiarity.history.values()
    ) == 5


# ==========================================================
# Shared familiarity attachment and centring
# ==========================================================




@pytest.fixture
def centering_lookup():

    return pd.DataFrame(
        {
            "raceId": [100, 100, 100, 101, 101],
            "driverId": [1, 2, 3, 1, 2],
            "tenure_raw": [0.0, 0.5, 1.0, 0.75, 0.25],
        }
    )


@pytest.fixture
def centering_observations():

    return pd.DataFrame(
        {
            "raceId": [
                100, 100, 100, 100,
                100, 101, 101,
            ],
            "driverId": [
                1, 2, 3, 2,
                3, 1, 2,
            ],
            "session": [
                "Q1", "Q1", "Q1", "Q2",
                "Q2", "Q1", "Q1",
            ],
            "constructorId": [
                10, 20, 30, 20,
                30, 10, 20,
            ],
            "weight": [
                1.4, 0.6, 0.8, 1.2,
                0.6, 1.4, 0.6,
            ],
        }
    )


# ==========================================================
# Output structure and lookup semantics
# ==========================================================


def test_centering_output_columns(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    assert actual.columns.tolist() == (
        centering_observations.columns.tolist()
        + ["tenure_raw", "tenure_c"]
    )


def test_centering_preserves_observation_count(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    assert len(actual) == len(
        centering_observations
    )


def test_centering_preserves_base_observations(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    pd.testing.assert_frame_equal(
        actual[centering_observations.columns],
        centering_observations,
        check_exact=True,
        check_dtype=True,
    )


def test_centering_exact_raw_values(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    np.testing.assert_array_equal(
        actual["tenure_raw"].to_numpy(),
        np.array(
            [0.0, 0.5, 1.0, 0.5, 1.0, 0.75, 0.25]
        ),
    )


def test_centering_uses_driver_and_race_keys(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    driver_one = actual.loc[
        actual["driverId"].eq(1)
    ]

    np.testing.assert_array_equal(
        driver_one["tenure_raw"].to_numpy(),
        np.array([0.0, 0.75]),
    )


def test_centering_does_not_require_constructor_key(
    centering_observations,
    centering_lookup,
):

    obs = centering_observations.drop(
        columns=["constructorId"]
    )

    actual = attach_centered_familiarity(
        obs,
        centering_lookup,
        ["raceId", "session"],
    )

    assert len(actual) == len(obs)

    assert actual["tenure_raw"].notna().all()


def test_centering_ignores_lookup_metadata(
    centering_observations,
    centering_lookup,
):

    expected = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    extended_lookup = centering_lookup.copy()

    extended_lookup["constructorId"] = 999

    extended_lookup["extra_metadata"] = "unused"

    actual = attach_centered_familiarity(
        centering_observations,
        extended_lookup,
        ["raceId", "session"],
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
    )


def test_centering_ignores_unused_lookup_rows(
    centering_observations,
    centering_lookup,
):

    expected = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    extra = pd.DataFrame(
        {
            "raceId": [999],
            "driverId": [999],
            "tenure_raw": [0.95],
        }
    )

    extended_lookup = pd.concat(
        [centering_lookup, extra],
        ignore_index=True,
    )

    actual = attach_centered_familiarity(
        centering_observations,
        extended_lookup,
        ["raceId", "session"],
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )


# ==========================================================
# Arithmetic centring
# ==========================================================


def test_centering_exact_session_values(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    expected = np.array(
        [
            -0.5, 0.0, 0.5,
            -0.25, 0.25,
            0.25, -0.25,
        ]
    )

    np.testing.assert_array_equal(
        actual["tenure_c"].to_numpy(),
        expected,
    )


def test_centering_is_unweighted(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    q1 = actual.loc[
        actual["raceId"].eq(100)
        & actual["session"].eq("Q1")
    ]

    arithmetic_mean = q1[
        "tenure_raw"
    ].mean()

    weighted_mean = np.average(
        q1["tenure_raw"],
        weights=q1["weight"],
    )

    assert not np.isclose(
        arithmetic_mean,
        weighted_mean,
    )

    np.testing.assert_array_equal(
        q1["tenure_c"].to_numpy(),
        q1["tenure_raw"].to_numpy()
        - arithmetic_mean,
    )


def test_centering_group_means_are_zero(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    means = actual.groupby(
        ["raceId", "session"]
    )["tenure_c"].mean()

    np.testing.assert_allclose(
        means.to_numpy(),
        np.zeros(len(means)),
        rtol=0.0,
        atol=1.0e-15,
    )


def test_centering_race_only(
    centering_observations,
    centering_lookup,
):

    obs = centering_observations.loc[
        centering_observations["session"].eq("Q1")
    ].reset_index(drop=True)

    actual = attach_centered_familiarity(
        obs,
        centering_lookup,
        ["raceId"],
    )

    np.testing.assert_array_equal(
        actual["tenure_c"].to_numpy(),
        np.array(
            [-0.5, 0.0, 0.5, 0.25, -0.25]
        ),
    )


def test_centering_string_and_list_grouping_equivalent(
    centering_observations,
    centering_lookup,
):

    actual_string = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        "raceId",
    )

    actual_list = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId"],
    )

    pd.testing.assert_frame_equal(
        actual_string,
        actual_list,
        check_exact=True,
        check_dtype=True,
    )


@pytest.mark.parametrize(
    "raw_value",
    [0.0, 0.25, 0.5, 0.75, 1.0],
)
def test_centering_singleton_group(raw_value):

    obs = pd.DataFrame(
        {
            "raceId": [100],
            "driverId": [1],
        }
    )

    cov = obs.copy()

    cov["tenure_raw"] = raw_value

    actual = attach_centered_familiarity(
        obs,
        cov,
        ["raceId"],
    )

    assert actual["tenure_raw"].iloc[0] == raw_value

    assert actual["tenure_c"].iloc[0] == 0.0


@pytest.mark.parametrize(
    "raw_value",
    [0.0, 0.5, 1.0],
)
def test_centering_constant_group(raw_value):

    obs = pd.DataFrame(
        {
            "raceId": [100, 100, 100],
            "driverId": [1, 2, 3],
        }
    )

    cov = obs.copy()

    cov["tenure_raw"] = raw_value

    actual = attach_centered_familiarity(
        obs,
        cov,
        ["raceId"],
    )

    np.testing.assert_array_equal(
        actual["tenure_c"].to_numpy(),
        np.zeros(3),
    )


def test_centering_repeated_driver_across_sessions(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    rows = actual.loc[
        actual["raceId"].eq(100)
        & actual["driverId"].eq(2)
    ]

    np.testing.assert_array_equal(
        rows["tenure_raw"].to_numpy(),
        np.array([0.5, 0.5]),
    )

    np.testing.assert_array_equal(
        rows["tenure_c"].to_numpy(),
        np.array([0.0, -0.25]),
    )


def test_centering_uses_only_observed_group_members(
    centering_lookup,
):

    obs = pd.DataFrame(
        {
            "raceId": [100, 100],
            "driverId": [2, 3],
        }
    )

    actual = attach_centered_familiarity(
        obs,
        centering_lookup,
        ["raceId"],
    )

    np.testing.assert_array_equal(
        actual["tenure_c"].to_numpy(),
        np.array([-0.25, 0.25]),
    )


# ==========================================================
# Validation and error handling
# ==========================================================


def test_centering_missing_lookup_key_rejected(
    centering_observations,
    centering_lookup,
):

    obs = centering_observations.copy()

    obs.loc[0, "driverId"] = 999

    with pytest.raises(
        RuntimeError,
        match="familiarity lookup failed",
    ):

        attach_centered_familiarity(
            obs,
            centering_lookup,
            ["raceId", "session"],
        )


def test_centering_missing_lookup_error_contains_label(
    centering_observations,
    centering_lookup,
):

    obs = centering_observations.copy()

    obs.loc[0, "driverId"] = 999

    with pytest.raises(
        RuntimeError,
        match="Synthetic qualifying",
    ):

        attach_centered_familiarity(
            obs,
            centering_lookup,
            ["raceId", "session"],
            label="Synthetic qualifying",
        )


def test_centering_missing_lookup_error_contains_identifier(
    centering_observations,
    centering_lookup,
):

    obs = centering_observations.copy()

    obs.loc[0, "driverId"] = 999

    with pytest.raises(
        RuntimeError,
        match="999",
    ):

        attach_centered_familiarity(
            obs,
            centering_lookup,
            ["raceId", "session"],
        )


def test_centering_missing_count_is_observation_count(
    centering_observations,
    centering_lookup,
):

    cov = centering_lookup.loc[
        ~(
            centering_lookup["raceId"].eq(100)
            & centering_lookup["driverId"].eq(2)
        )
    ].copy()

    # Driver 2 appears in both Q1 and Q2.

    with pytest.raises(
        RuntimeError,
        match="2 observations",
    ):

        attach_centered_familiarity(
            centering_observations,
            cov,
            ["raceId", "session"],
        )


def test_centering_null_familiarity_rejected(
    centering_observations,
    centering_lookup,
):

    cov = centering_lookup.copy()

    cov.loc[0, "tenure_raw"] = np.nan

    with pytest.raises(
        RuntimeError,
        match="familiarity lookup failed",
    ):

        attach_centered_familiarity(
            centering_observations,
            cov,
            ["raceId", "session"],
        )


@pytest.mark.parametrize(
    "conflicting",
    [False, True],
)
def test_centering_duplicate_lookup_keys_rejected(
    centering_observations,
    centering_lookup,
    conflicting,
):

    duplicate = centering_lookup.iloc[
        [0]
    ].copy()

    if conflicting:

        duplicate["tenure_raw"] = 0.99

    cov = pd.concat(
        [centering_lookup, duplicate],
        ignore_index=True,
    )

    with pytest.raises(
        pd.errors.MergeError
    ):

        attach_centered_familiarity(
            centering_observations,
            cov,
            ["raceId", "session"],
        )


@pytest.mark.parametrize(
    "existing_cols",
    [
        ["tenure_raw"],
        ["tenure_c"],
        ["tenure_raw", "tenure_c"],
    ],
)
def test_centering_existing_columns_rejected(
    centering_observations,
    centering_lookup,
    existing_cols,
):

    obs = centering_observations.copy()

    for col in existing_cols:

        obs[col] = 0.0

    with pytest.raises(
        ValueError,
        match="familiarity columns already exist",
    ):

        attach_centered_familiarity(
            obs,
            centering_lookup,
            ["raceId", "session"],
        )


def test_centering_empty_observations(
    centering_observations,
    centering_lookup,
):

    obs = centering_observations.iloc[
        0:0
    ].copy()

    actual = attach_centered_familiarity(
        obs,
        centering_lookup,
        ["raceId", "session"],
    )

    assert actual.empty

    assert actual.columns.tolist() == (
        obs.columns.tolist()
        + ["tenure_raw", "tenure_c"]
    )


def test_centering_empty_lookup_rejected(
    centering_observations,
    centering_lookup,
):

    cov = centering_lookup.iloc[
        0:0
    ].copy()

    with pytest.raises(
        RuntimeError,
        match="7 observations",
    ):

        attach_centered_familiarity(
            centering_observations,
            cov,
            ["raceId", "session"],
        )


@pytest.mark.parametrize(
    "missing_col",
    ["raceId", "driverId", "tenure_raw"],
)
def test_centering_missing_lookup_column_rejected(
    centering_observations,
    centering_lookup,
    missing_col,
):

    cov = centering_lookup.drop(
        columns=[missing_col]
    )

    with pytest.raises(KeyError):

        attach_centered_familiarity(
            centering_observations,
            cov,
            ["raceId", "session"],
        )


def test_centering_unknown_group_column_rejected(
    centering_observations,
    centering_lookup,
):

    with pytest.raises(KeyError):

        attach_centered_familiarity(
            centering_observations,
            centering_lookup,
            ["unknown_group"],
        )


# ==========================================================
# Ordering, determinism and mutation protection
# ==========================================================


def test_centering_preserves_observation_order(
    centering_observations,
    centering_lookup,
):

    obs = centering_observations.sample(
        frac=1.0,
        random_state=42,
    ).reset_index(drop=True)

    actual = attach_centered_familiarity(
        obs,
        centering_lookup,
        ["raceId", "session"],
    )

    pd.testing.assert_frame_equal(
        actual[obs.columns],
        obs,
        check_exact=True,
        check_dtype=True,
    )


def test_centering_lookup_order_does_not_matter(
    centering_observations,
    centering_lookup,
):

    expected = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    shuffled_lookup = centering_lookup.sample(
        frac=1.0,
        random_state=42,
    )

    actual = attach_centered_familiarity(
        centering_observations,
        shuffled_lookup,
        ["raceId", "session"],
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
    )


def test_centering_repeat_build_is_exact(
    centering_observations,
    centering_lookup,
):

    first = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    second = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=True,
        check_dtype=True,
    )


def test_centering_does_not_mutate_observations(
    centering_observations,
    centering_lookup,
):

    before = centering_observations.copy(
        deep=True
    )

    attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    pd.testing.assert_frame_equal(
        centering_observations,
        before,
        check_exact=True,
        check_dtype=True,
    )


def test_centering_does_not_mutate_lookup(
    centering_observations,
    centering_lookup,
):

    before = centering_lookup.copy(
        deep=True
    )

    attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    pd.testing.assert_frame_equal(
        centering_lookup,
        before,
        check_exact=True,
        check_dtype=True,
    )


def test_centering_failure_does_not_mutate_inputs(
    centering_observations,
    centering_lookup,
):

    obs = centering_observations.copy()

    obs.loc[0, "driverId"] = 999

    obs_before = obs.copy(deep=True)

    cov_before = centering_lookup.copy(
        deep=True
    )

    with pytest.raises(RuntimeError):

        attach_centered_familiarity(
            obs,
            centering_lookup,
            ["raceId", "session"],
        )

    pd.testing.assert_frame_equal(
        obs,
        obs_before,
        check_exact=True,
        check_dtype=True,
    )

    pd.testing.assert_frame_equal(
        centering_lookup,
        cov_before,
        check_exact=True,
        check_dtype=True,
    )


def test_centering_output_familiarity_dtypes(
    centering_observations,
    centering_lookup,
):

    actual = attach_centered_familiarity(
        centering_observations,
        centering_lookup,
        ["raceId", "session"],
    )

    assert actual["tenure_raw"].dtype == np.dtype(
        "float64"
    )

    assert actual["tenure_c"].dtype == np.dtype(
        "float64"
    )
