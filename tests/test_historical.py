"""Synthetic regression tests for historical ordinal ranking features."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pantheon.config import ProjectPaths, live_config
from pantheon.data.ergast import RawTables

from pantheon.features.historical import (
    HISTORICAL_QUALIFYING_MIN_FIELD,
    HISTORICAL_RACE_MIN_FIELD,
    HISTORICAL_QUALIFYING_COLUMNS,
    HISTORICAL_RACE_COLUMNS,
    prepare_historical_results,
    build_base_historical_qualifying,
    build_base_historical_race,
    build_historical_rankings,
)


# ==========================================================
# Synthetic fixtures and helpers
# ==========================================================


@pytest.fixture
def cfg():

    return live_config(
        ProjectPaths.discover(),
        live_year=2026,
    )


def make_result(
    driver_id,
    *,
    race_id=100,
    constructor_id=10,
    grid=None,
    position=None,
    status_id=1,
):

    return {
        "raceId": race_id,
        "driverId": driver_id,
        "constructorId": constructor_id,
        "grid": driver_id if grid is None else grid,
        "positionOrder": (
            driver_id if position is None else position
        ),
        "statusId": status_id,
    }


def make_field(
    n_drivers=12,
    *,
    race_id=100,
):

    return [
        make_result(
            driver_id,
            race_id=race_id,
        )
        for driver_id in range(1, n_drivers + 1)
    ]


def make_raw(
    rows,
    *,
    race_years=None,
    status_map=None,
):

    if race_years is None:

        race_years = {
            100: 1990,
        }

    if status_map is None:

        status_map = {
            1: "Finished",
            2: "+1 Lap",
            3: "+2 Laps",
            4: "Engine",
            5: "Accident",
            6: "Disqualified",
            7: "Did not qualify",
        }

    results = pd.DataFrame(
        rows,
        columns=[
            "raceId",
            "driverId",
            "constructorId",
            "grid",
            "positionOrder",
            "statusId",
        ],
    )

    races = pd.DataFrame(
        [
            {
                "raceId": race_id,
                "year": year,
                "round": i + 1,
            }
            for i, (race_id, year) in enumerate(
                race_years.items()
            )
        ]
    )

    driver_ids = sorted(
        results["driverId"].unique()
    )

    constructor_ids = sorted(
        results["constructorId"].unique()
    )

    driver_ref = {
        driver_id: f"driver_{driver_id}"
        for driver_id in driver_ids
    }

    constructor_ref = {
        constructor_id: f"team_{constructor_id}"
        for constructor_id in constructor_ids
    }

    drivers = pd.DataFrame(
        {
            "driverId": list(driver_ref),
            "driverRef": list(driver_ref.values()),
        }
    )

    constructors = pd.DataFrame(
        {
            "constructorId": list(constructor_ref),
            "constructorRef": list(
                constructor_ref.values()
            ),
        }
    )

    status = pd.DataFrame(
        {
            "statusId": list(status_map),
            "status": list(status_map.values()),
        }
    )

    return RawTables(
        races=races,
        drivers=drivers,
        results=results,
        laps=pd.DataFrame(),
        qualifying=pd.DataFrame(),
        constructors=constructors,
        status=status,
        driver_ref=driver_ref,
        driver_id={
            ref: driver_id
            for driver_id, ref in driver_ref.items()
        },
        constructor_ref=constructor_ref,
        status_map=status_map.copy(),
    )


def make_cov(raw):

    cov = raw.results[
        ["raceId", "driverId"]
    ].drop_duplicates().reset_index(drop=True)

    cov["tenure_raw"] = (
        cov["driverId"].astype(float) / 100.0
    )

    return cov


def assert_exact(actual, expected):

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


def prepare(rows, cfg, **kwargs):

    return prepare_historical_results(
        make_raw(rows, **kwargs),
        cfg,
    )


# ==========================================================
# 1. Locked historical methodology
# ==========================================================


def test_qualifying_minimum_field():

    assert HISTORICAL_QUALIFYING_MIN_FIELD == 10


def test_race_minimum_field():

    assert HISTORICAL_RACE_MIN_FIELD == 8


# ==========================================================
# 2. Shared historical preprocessing
# ==========================================================


@pytest.mark.parametrize(
    "year,expected",
    [
        (1950, False),
        (1981, False),
        (1982, True),
        (1983, True),
        (1990, True),
        (1994, True),
        (1995, True),
        (1996, False),
        (2025, False),
        (2026, False),
    ],
)
def test_historical_year_boundaries(
    cfg,
    year,
    expected,
):

    results = prepare(
        make_field(),
        cfg,
        race_years={100: year},
    )

    assert len(results) == (
        12 if expected else 0
    )


def test_configurable_historical_bounds(cfg):

    custom_cfg = replace(
        cfg,
        historical_floor_year=1985,
        historical_ceiling_year=1990,
    )

    race_years = {
        100: 1984,
        101: 1985,
        102: 1990,
        103: 1991,
    }

    rows = [
        make_result(1, race_id=race_id)
        for race_id in race_years
    ]

    results = prepare(
        rows,
        custom_cfg,
        race_years=race_years,
    )

    assert set(results["raceId"]) == {
        101,
        102,
    }


@pytest.mark.parametrize(
    "value,expected",
    [
        (1, 1.0),
        ("2", 2.0),
        ("3.5", 3.5),
        (0, 0.0),
        (-1, -1.0),
        ("", np.nan),
        (r"\N", np.nan),
        ("invalid", np.nan),
        (np.nan, np.nan),
    ],
)
@pytest.mark.parametrize(
    "column",
    ["grid", "positionOrder"],
)
def test_numeric_rank_conversion(
    cfg,
    value,
    expected,
    column,
):

    row = make_result(1)

    row[column] = value

    results = prepare(
        [row],
        cfg,
    )

    actual = results.iloc[0][column]

    if pd.isna(expected):

        assert pd.isna(actual)

    else:

        assert actual == expected


@pytest.mark.parametrize(
    "status,expected",
    [
        ("Finished", "finished"),
        ("FINISHED", "finished"),
        ("+1 Lap", "+1 lap"),
        ("+2 LAPS", "+2 laps"),
        ("Engine", "engine"),
        ("Accident", "accident"),
        (" Finished ", " finished "),
        (None, ""),
    ],
)
def test_status_normalisation(
    cfg,
    status,
    expected,
):

    results = prepare(
        [make_result(1)],
        cfg,
        status_map={1: status},
    )

    assert results.iloc[0]["status_str"] == expected


def test_unknown_status_maps_to_empty_string(cfg):

    results = prepare(
        [
            make_result(
                1,
                status_id=999,
            )
        ],
        cfg,
    )

    assert results.iloc[0]["status_str"] == ""


def test_driver_mapping(cfg):

    results = prepare(
        [make_result(7)],
        cfg,
    )

    assert results.iloc[0]["driver"] == "driver_7"


def test_missing_driver_mapping_not_imputed(cfg):

    raw = make_raw(
        [make_result(1)]
    )

    raw.driver_ref.clear()

    results = prepare_historical_results(
        raw,
        cfg,
    )

    assert pd.isna(
        results.iloc[0]["driver"]
    )


def test_missing_race_metadata_excluded(cfg):

    results = prepare(
        [
            make_result(
                1,
                race_id=999,
            )
        ],
        cfg,
    )

    assert results.empty


def test_duplicate_race_metadata_rejected(cfg):

    raw = make_raw(
        make_field()
    )

    raw.races = pd.concat(
        [
            raw.races,
            raw.races,
        ],
        ignore_index=True,
    )

    with pytest.raises(pd.errors.MergeError):

        prepare_historical_results(
            raw,
            cfg,
        )


# ==========================================================
# 3. Historical qualifying eligibility
# ==========================================================


@pytest.mark.parametrize(
    "n_drivers,expected",
    [
        (0, 0),
        (1, 0),
        (7, 0),
        (8, 0),
        (9, 0),
        (10, 10),
        (11, 11),
        (12, 12),
        (28, 28),
    ],
)
def test_qualifying_field_threshold(
    cfg,
    n_drivers,
    expected,
):

    results = prepare(
        make_field(n_drivers),
        cfg,
    )

    hist_q = build_base_historical_qualifying(
        results
    )

    assert len(hist_q) == expected

    assert tuple(
        hist_q.columns
    ) == HISTORICAL_QUALIFYING_COLUMNS


@pytest.mark.parametrize(
    "grid",
    [
        0,
        -1,
        -10,
        "",
        r"\N",
        "invalid",
        np.nan,
    ],
)
def test_invalid_grid_excluded(
    cfg,
    grid,
):

    rows = make_field(12)

    rows[0]["grid"] = grid

    results = prepare(
        rows,
        cfg,
    )

    hist_q = build_base_historical_qualifying(
        results
    )

    assert len(hist_q) == 11

    assert 1 not in set(
        hist_q["driverId"]
    )


@pytest.mark.parametrize(
    "status_id",
    [1, 2, 3, 4, 5, 6, 7, 999],
)
def test_qualifying_independent_of_race_status(
    cfg,
    status_id,
):

    rows = make_field()

    rows[0]["statusId"] = status_id

    results = prepare(
        rows,
        cfg,
    )

    hist_q = build_base_historical_qualifying(
        results
    )

    assert len(hist_q) == 12

    assert 1 in set(
        hist_q["driverId"]
    )


def test_qualifying_independent_of_finishing_position(cfg):

    rows = make_field()

    rows[0]["positionOrder"] = np.nan

    hist_q = build_base_historical_qualifying(
        prepare(rows, cfg)
    )

    assert len(hist_q) == 12


def test_qualifying_duplicate_driver_keeps_best_grid(cfg):

    rows = make_field()

    rows[0]["grid"] = 20

    rows.append(
        make_result(
            1,
            grid=1,
        )
    )

    hist_q = build_base_historical_qualifying(
        prepare(rows, cfg)
    )

    assert len(hist_q) == 12

    selected = hist_q.loc[
        hist_q["driverId"].eq(1)
    ]

    assert len(selected) == 1

    assert selected.iloc[0]["grid"] == 1


def test_qualifying_field_counts_unique_drivers(cfg):

    rows = make_field(9)

    rows.append(
        make_result(1)
    )

    hist_q = build_base_historical_qualifying(
        prepare(rows, cfg)
    )

    assert hist_q.empty


def test_qualifying_field_filter_after_grid_filter(cfg):

    rows = make_field(10)

    rows[0]["grid"] = 0

    hist_q = build_base_historical_qualifying(
        prepare(rows, cfg)
    )

    assert hist_q.empty


# ==========================================================
# 4. Historical race eligibility
# ==========================================================


@pytest.mark.parametrize(
    "n_drivers,expected",
    [
        (0, 0),
        (1, 0),
        (6, 0),
        (7, 0),
        (8, 8),
        (9, 9),
        (10, 10),
        (12, 12),
        (20, 20),
    ],
)
def test_race_field_threshold(
    cfg,
    n_drivers,
    expected,
):

    results = prepare(
        make_field(n_drivers),
        cfg,
    )

    hist_race = build_base_historical_race(
        results
    )

    assert len(hist_race) == expected

    assert tuple(
        hist_race.columns
    ) == HISTORICAL_RACE_COLUMNS


@pytest.mark.parametrize(
    "status",
    [
        "Finished",
        "FINISHED",
        "finished",
        "+1 Lap",
        "+2 Laps",
        "+8 Laps",
        "+10 Laps",
        "+1 lap",
        "+2  laps",
        "+3\tlaps",
    ],
)
def test_eligible_race_status(
    cfg,
    status,
):

    rows = make_field()

    rows[0]["statusId"] = 99

    results = prepare(
        rows,
        cfg,
        status_map={
            1: "Finished",
            99: status,
        },
    )

    hist_race = build_base_historical_race(
        results
    )

    assert len(hist_race) == 12

    assert 1 in set(
        hist_race["driverId"]
    )


@pytest.mark.parametrize(
    "status",
    [
        "Engine",
        "Accident",
        "Collision",
        "Retired",
        "Disqualified",
        "Did not start",
        "Did not qualify",
        "Classified",
        "Not classified",
        "Finished late",
        " Finished",
        "Finished ",
        "+1Lap",
        "1 Lap",
        "-1 Lap",
        "+1 Lap retired",
        "+x Laps",
        "",
        None,
    ],
)
def test_ineligible_race_status(
    cfg,
    status,
):

    rows = make_field()

    rows[0]["statusId"] = 99

    results = prepare(
        rows,
        cfg,
        status_map={
            1: "Finished",
            99: status,
        },
    )

    hist_race = build_base_historical_race(
        results
    )

    assert len(hist_race) == 11

    assert 1 not in set(
        hist_race["driverId"]
    )


@pytest.mark.parametrize(
    "position",
    [
        0,
        -1,
        -10,
        "",
        r"\N",
        "invalid",
        np.nan,
    ],
)
def test_invalid_finishing_position_excluded(
    cfg,
    position,
):

    rows = make_field()

    rows[0]["positionOrder"] = position

    hist_race = build_base_historical_race(
        prepare(rows, cfg)
    )

    assert len(hist_race) == 11

    assert 1 not in set(
        hist_race["driverId"]
    )


def test_race_independent_of_grid_position(cfg):

    rows = make_field()

    rows[0]["grid"] = 0

    hist_race = build_base_historical_race(
        prepare(rows, cfg)
    )

    assert len(hist_race) == 12


def test_race_unknown_status_excluded(cfg):

    rows = make_field()

    rows[0]["statusId"] = 999

    hist_race = build_base_historical_race(
        prepare(rows, cfg)
    )

    assert len(hist_race) == 11


def test_race_duplicate_driver_keeps_best_position(cfg):

    rows = make_field()

    rows[0]["positionOrder"] = 20

    rows.append(
        make_result(
            1,
            position=1,
        )
    )

    hist_race = build_base_historical_race(
        prepare(rows, cfg)
    )

    assert len(hist_race) == 12

    selected = hist_race.loc[
        hist_race["driverId"].eq(1)
    ]

    assert len(selected) == 1

    assert selected.iloc[0]["positionOrder"] == 1


def test_race_field_counts_unique_drivers(cfg):

    rows = make_field(7)

    rows.append(
        make_result(1)
    )

    hist_race = build_base_historical_race(
        prepare(rows, cfg)
    )

    assert hist_race.empty


def test_race_field_filter_after_status_filter(cfg):

    rows = make_field(8)

    rows[0]["statusId"] = 4

    hist_race = build_base_historical_race(
        prepare(rows, cfg)
    )

    assert hist_race.empty


def test_race_field_filter_after_position_filter(cfg):

    rows = make_field(8)

    rows[0]["positionOrder"] = 0

    hist_race = build_base_historical_race(
        prepare(rows, cfg)
    )

    assert hist_race.empty


# ==========================================================
# 5. Ranking semantics and ordering
# ==========================================================


@pytest.mark.parametrize(
    "builder,rank_column",
    [
        (
            build_base_historical_qualifying,
            "grid",
        ),
        (
            build_base_historical_race,
            "positionOrder",
        ),
    ],
)
def test_original_ranks_preserved(
    cfg,
    builder,
    rank_column,
):

    rows = make_field()

    for i, row in enumerate(rows):

        row[rank_column] = 2 * i + 1

    table = builder(
        prepare(rows, cfg)
    )

    expected = list(
        range(1, 24, 2)
    )

    assert table["rank_value"].tolist() == expected

    assert table[rank_column].tolist() == expected


@pytest.mark.parametrize(
    "builder,rank_column",
    [
        (
            build_base_historical_qualifying,
            "grid",
        ),
        (
            build_base_historical_race,
            "positionOrder",
        ),
    ],
)
def test_rank_ties_preserved(
    cfg,
    builder,
    rank_column,
):

    rows = make_field()

    rows[1][rank_column] = 1

    table = builder(
        prepare(rows, cfg)
    )

    assert len(table) == 12

    assert table["rank_value"].eq(1).sum() == 2


@pytest.mark.parametrize(
    "builder",
    [
        build_base_historical_qualifying,
        build_base_historical_race,
    ],
)
def test_sorted_race_and_rank_order(
    cfg,
    builder,
):

    rows = (
        make_field(race_id=101)
        + make_field(race_id=100)
    )

    rows.reverse()

    results = prepare(
        rows,
        cfg,
        race_years={
            100: 1991,
            101: 1990,
        },
    )

    table = builder(results)

    assert table["raceId"].tolist() == (
        [100] * 12 + [101] * 12
    )

    assert table["rank_value"].tolist() == (
        list(range(1, 13)) * 2
    )

    assert table.index.equals(
        pd.RangeIndex(24)
    )


@pytest.mark.parametrize(
    "builder",
    [
        build_base_historical_qualifying,
        build_base_historical_race,
    ],
)
def test_field_eligibility_independent_by_race(
    cfg,
    builder,
):

    rows = (
        make_field(7, race_id=100)
        + make_field(12, race_id=101)
    )

    results = prepare(
        rows,
        cfg,
        race_years={
            100: 1990,
            101: 1990,
        },
    )

    table = builder(results)

    assert len(table) == 12

    assert set(table["raceId"]) == {101}


@pytest.mark.parametrize(
    "builder",
    [
        build_base_historical_qualifying,
        build_base_historical_race,
    ],
)
def test_base_builder_determinism(
    cfg,
    builder,
):

    results = prepare(
        make_field(),
        cfg,
    )

    assert_exact(
        builder(results),
        builder(results),
    )


@pytest.mark.parametrize(
    "builder",
    [
        build_base_historical_qualifying,
        build_base_historical_race,
    ],
)
def test_base_builder_input_protection(
    cfg,
    builder,
):

    results = prepare(
        make_field(),
        cfg,
    )

    before = results.copy(deep=True)

    builder(results)

    assert_exact(
        results,
        before,
    )


@pytest.mark.parametrize(
    "builder",
    [
        build_base_historical_qualifying,
        build_base_historical_race,
    ],
)
def test_base_builder_shuffle_invariance_without_ties(
    cfg,
    builder,
):

    results = prepare(
        make_field(),
        cfg,
    )

    shuffled = results.sample(
        frac=1,
        random_state=42,
    )

    assert_exact(
        builder(results),
        builder(shuffled),
    )


# ==========================================================
# 6. Complete historical ranking construction
# ==========================================================


def test_complete_output_contract(cfg):

    raw = make_raw(
        make_field()
    )

    cov = make_cov(raw)

    output = build_historical_rankings(
        raw,
        cov,
        cfg,
    )

    assert isinstance(output, tuple)

    assert len(output) == 2

    hist_q, hist_race = output

    assert hist_q.shape == (12, 10)

    assert hist_race.shape == (12, 11)

    assert tuple(hist_q.columns) == (
        *HISTORICAL_QUALIFYING_COLUMNS,
        "tenure_raw",
        "tenure_c",
    )

    assert tuple(hist_race.columns) == (
        *HISTORICAL_RACE_COLUMNS,
        "tenure_raw",
        "tenure_c",
    )


def test_complete_familiarity_values(cfg):

    raw = make_raw(
        make_field()
    )

    cov = make_cov(raw)

    hist_q, hist_race = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    expected_raw = (
        np.arange(1, 13, dtype=float)
        / 100.0
    )

    expected_centered = (
        expected_raw - expected_raw.mean()
    )

    for table in (hist_q, hist_race):

        np.testing.assert_array_equal(
            table["tenure_raw"].to_numpy(),
            expected_raw,
        )

        np.testing.assert_allclose(
            table["tenure_c"].to_numpy(),
            expected_centered,
            rtol=0,
            atol=1e-15,
        )


def test_population_specific_familiarity_centring(cfg):

    rows = make_field()

    rows[-1]["statusId"] = 4

    raw = make_raw(rows)

    cov = make_cov(raw)

    hist_q, hist_race = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    assert len(hist_q) == 12

    assert len(hist_race) == 11

    assert abs(
        hist_q["tenure_c"].mean()
    ) < 1e-15

    assert abs(
        hist_race["tenure_c"].mean()
    ) < 1e-15

    shared = hist_q.merge(
        hist_race,
        on=["raceId", "driverId"],
        suffixes=("_q", "_r"),
        validate="one_to_one",
    )

    np.testing.assert_array_equal(
        shared["tenure_raw_q"],
        shared["tenure_raw_r"],
    )

    assert not np.allclose(
        shared["tenure_c_q"],
        shared["tenure_c_r"],
    )

    np.testing.assert_allclose(
        shared["tenure_c_r"]
        - shared["tenure_c_q"],
        0.005,
        rtol=0,
        atol=1e-15,
    )


def test_familiarity_centred_independently_by_race(cfg):

    raw = make_raw(
        make_field(race_id=100)
        + make_field(race_id=101),
        race_years={
            100: 1990,
            101: 1990,
        },
    )

    cov = make_cov(raw)

    cov.loc[
        cov["raceId"].eq(101),
        "tenure_raw",
    ] += 0.5

    hist_q, hist_race = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    for table in (hist_q, hist_race):

        means = table.groupby(
            "raceId"
        )["tenure_c"].mean()

        assert len(means) == 2

        assert means.abs().max() < 1e-15


def test_missing_qualifying_familiarity_rejected(cfg):

    raw = make_raw(
        make_field()
    )

    cov = make_cov(raw)

    cov = cov.loc[
        ~cov["driverId"].eq(1)
    ].copy()

    with pytest.raises(
        RuntimeError,
        match="Historical qualifying",
    ):

        build_historical_rankings(
            raw,
            cov,
            cfg,
        )


def test_missing_race_only_familiarity_rejected(cfg):

    rows = make_field()

    rows[0]["grid"] = 0

    raw = make_raw(rows)

    cov = make_cov(raw)

    cov = cov.loc[
        ~cov["driverId"].eq(1)
    ].copy()

    with pytest.raises(
        RuntimeError,
        match="Historical race",
    ):

        build_historical_rankings(
            raw,
            cov,
            cfg,
        )


def test_duplicate_familiarity_rejected(cfg):

    raw = make_raw(
        make_field()
    )

    cov = make_cov(raw)

    cov = pd.concat(
        [
            cov,
            cov.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(pd.errors.MergeError):

        build_historical_rankings(
            raw,
            cov,
            cfg,
        )


def test_unused_familiarity_context_allowed(cfg):

    raw = make_raw(
        make_field()
    )

    cov = make_cov(raw)

    expected_q, expected_r = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    extra = pd.DataFrame(
        [
            {
                "raceId": 999,
                "driverId": 999,
                "tenure_raw": 0.5,
            }
        ]
    )

    expanded = pd.concat(
        [cov, extra],
        ignore_index=True,
    )

    actual_q, actual_r = (
        build_historical_rankings(
            raw,
            expanded,
            cfg,
        )
    )

    assert_exact(actual_q, expected_q)

    assert_exact(actual_r, expected_r)


def test_complete_empty_historical_population(cfg):

    raw = make_raw(
        make_field(),
        race_years={100: 2026},
    )

    cov = make_cov(raw)

    hist_q, hist_race = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    assert hist_q.shape == (0, 10)

    assert hist_race.shape == (0, 11)


def test_complete_no_model_indices(cfg):

    raw = make_raw(
        make_field()
    )

    cov = make_cov(raw)

    hist_q, hist_race = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    forbidden = {
        "dy",
        "dy_a",
        "dy_b",
        "csy",
    }

    assert forbidden.isdisjoint(
        hist_q.columns
    )

    assert forbidden.isdisjoint(
        hist_race.columns
    )


def test_complete_determinism(cfg):

    raw = make_raw(
        make_field()
    )

    cov = make_cov(raw)

    first_q, first_r = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    second_q, second_r = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    assert_exact(first_q, second_q)

    assert_exact(first_r, second_r)


def test_complete_input_protection(cfg):

    raw = make_raw(
        make_field()
    )

    cov = make_cov(raw)

    table_names = (
        "races",
        "drivers",
        "results",
        "laps",
        "qualifying",
        "constructors",
        "status",
    )

    lookup_names = (
        "driver_ref",
        "driver_id",
        "constructor_ref",
        "status_map",
    )

    tables_before = {
        name: getattr(raw, name).copy(deep=True)
        for name in table_names
    }

    lookups_before = {
        name: getattr(raw, name).copy()
        for name in lookup_names
    }

    cov_before = cov.copy(deep=True)

    build_historical_rankings(
        raw,
        cov,
        cfg,
    )

    for name in table_names:

        assert_exact(
            getattr(raw, name),
            tables_before[name],
        )

    for name in lookup_names:

        assert (
            getattr(raw, name)
            == lookups_before[name]
        )

    assert_exact(
        cov,
        cov_before,
    )
