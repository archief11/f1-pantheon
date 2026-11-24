"""Regression tests for live-season data augmentation."""

from dataclasses import replace

import pandas as pd
import pytest

from pantheon.data.live import (
    LiveSeasonResult,
    _snapshot_paths,
    _build_schedule_lookup,
    _discover_completed_rounds,
    _capture_metadata_baseline,
    _build_cumulative_metadata,
)

from pantheon.data.ergast import RawTables


# ==========================================================
# Synthetic fixtures
# ==========================================================


@pytest.fixture
def synthetic_raw():

    return RawTables(
        races=pd.DataFrame({
            "raceId": [100, 101],
            "year": [2025, 2025],
            "round": [1, 2],
        }),

        drivers=pd.DataFrame({
            "driverId": [1, 2],
            "driverRef": ["driver_a", "driver_b"],
        }),

        results=pd.DataFrame({
            "raceId": [100, 101],
            "driverId": [1, 2],
            "constructorId": [10, 10],
            "statusId": [1, 1],
        }),

        laps=pd.DataFrame({
            "raceId": [100, 101],
            "driverId": [1, 2],
            "lap": [1, 1],
        }),

        qualifying=pd.DataFrame({
            "raceId": [100, 101],
            "driverId": [1, 2],
            "constructorId": [10, 10],
        }),

        constructors=pd.DataFrame({
            "constructorId": [10],
            "constructorRef": ["constructor_a"],
        }),

        status=pd.DataFrame({
            "statusId": [1],
            "status": ["Finished"],
        }),

        driver_ref={
            1: "driver_a",
            2: "driver_b",
        },

        driver_id={
            "driver_a": 1,
            "driver_b": 2,
        },

        constructor_ref={
            10: "constructor_a",
        },

        status_map={
            1: "Finished",
        },
    )


@pytest.fixture
def synthetic_schedule_pages():

    return [
        {
            "MRData": {
                "RaceTable": {
                    "Races": [
                        {
                            "season": "2026",
                            "round": str(rr),
                            "raceName": f"Grand Prix {rr}",
                        }
                        for rr in range(1, 5)
                    ]
                }
            }
        }
    ]


def make_result_pages(rounds):

    return [
        {
            "MRData": {
                "RaceTable": {
                    "Races": [
                        {
                            "season": "2026",
                            "round": str(rr),
                            "Results": [
                                {"position": "1"}
                            ],
                        }
                        for rr in rounds
                    ]
                }
            }
        }
    ]


@pytest.fixture
def synthetic_result(synthetic_raw):

    return LiveSeasonResult(
        year=2026,

        schedule=pd.DataFrame({
            "round": [1, 2, 3, 4],
            "completed": [True, True, False, False],
        }),

        completed_rounds=(1, 2),

        coverage=None,

        metadata_baseline=_capture_metadata_baseline(
            synthetic_raw
        ),

        race_id_by_round={
            1: 102,
            2: 103,
        },

        unknown_circuit_refs=(),
    )


# ==========================================================
# Live season result properties
# ==========================================================


def test_completed_grands_prix(synthetic_result):

    assert synthetic_result.completed_grands_prix == 2


def test_scheduled_grands_prix(synthetic_result):

    assert synthetic_result.scheduled_grands_prix == 4


def test_latest_completed_round(synthetic_result):

    assert synthetic_result.latest_completed_round == 2


def test_season_fraction(synthetic_result):

    assert synthetic_result.season_fraction == 0.5


def test_empty_completed_rounds(synthetic_result):

    result = replace(
        synthetic_result,
        completed_rounds=(),
    )

    assert result.completed_grands_prix == 0

    assert result.latest_completed_round is None

    assert result.season_fraction == 0.0


def test_empty_schedule(synthetic_result):

    result = replace(
        synthetic_result,
        schedule=pd.DataFrame(),
        completed_rounds=(),
    )

    assert result.scheduled_grands_prix == 0

    assert result.season_fraction == 0.0


def test_nonconsecutive_completed_rounds(synthetic_result):

    result = replace(
        synthetic_result,
        completed_rounds=(1, 3),
    )

    assert result.completed_grands_prix == 2

    assert result.latest_completed_round == 3

    assert result.season_fraction == 0.5


# ==========================================================
# Snapshot paths
# ==========================================================


def test_snapshot_path_keys(tmp_path):

    paths = _snapshot_paths(
        tmp_path,
        2026,
    )

    assert set(paths) == {
        "races",
        "results",
        "qualifying",
        "laps",
        "drivers",
        "constructors",
        "status",
    }


@pytest.mark.parametrize(
    "key,filename",
    [
        ("races", "races_2026_live.csv"),
        ("results", "results_2026_live.csv"),
        ("qualifying", "qualifying_2026_live.csv"),
        ("laps", "lap_times_2026_live.csv"),
        ("drivers", "new_drivers_2026_live.csv"),
        ("constructors", "new_constructors_2026_live.csv"),
        ("status", "new_status_2026_live.csv"),
    ],
)
def test_snapshot_filenames(tmp_path, key, filename):

    paths = _snapshot_paths(
        tmp_path,
        2026,
    )

    assert paths[key] == (
        tmp_path
        / "ergast_compatible"
        / filename
    )


def test_snapshot_paths_are_year_independent(tmp_path):

    paths = _snapshot_paths(
        tmp_path,
        2027,
    )

    assert all(
        path.name.endswith("_2027_live.csv")
        for path in paths.values()
    )


def test_snapshot_paths_do_not_create_directories(tmp_path):

    cache = tmp_path / "missing_cache"

    _snapshot_paths(
        cache,
        2026,
    )

    assert not cache.exists()


# ==========================================================
# Schedule and completed-round discovery
# ==========================================================


def test_schedule_lookup(synthetic_schedule_pages):

    schedule = _build_schedule_lookup(
        synthetic_schedule_pages
    )

    assert set(schedule) == {1, 2, 3, 4}

    assert schedule[1]["raceName"] == "Grand Prix 1"

    assert schedule[4]["raceName"] == "Grand Prix 4"


def test_completed_round_discovery(synthetic_schedule_pages):

    schedule = _build_schedule_lookup(
        synthetic_schedule_pages
    )

    completed = _discover_completed_rounds(
        make_result_pages([1, 2]),
        schedule,
    )

    assert completed == (1, 2)


def test_completed_rounds_are_sorted(synthetic_schedule_pages):

    schedule = _build_schedule_lookup(
        synthetic_schedule_pages
    )

    completed = _discover_completed_rounds(
        make_result_pages([3, 1, 2]),
        schedule,
    )

    assert completed == (1, 2, 3)


def test_duplicate_completed_rounds_are_collapsed(
    synthetic_schedule_pages,
):

    schedule = _build_schedule_lookup(
        synthetic_schedule_pages
    )

    completed = _discover_completed_rounds(
        make_result_pages([1, 1, 2]),
        schedule,
    )

    assert completed == (1, 2)


def test_future_rounds_are_not_completed(
    synthetic_schedule_pages,
):

    schedule = _build_schedule_lookup(
        synthetic_schedule_pages
    )

    completed = _discover_completed_rounds(
        make_result_pages([1, 2]),
        schedule,
    )

    assert set(schedule) - set(completed) == {3, 4}


def test_empty_completed_rounds_rejected(
    synthetic_schedule_pages,
):

    schedule = _build_schedule_lookup(
        synthetic_schedule_pages
    )

    with pytest.raises(RuntimeError):

        _discover_completed_rounds(
            make_result_pages([]),
            schedule,
        )


def test_unknown_completed_round_rejected(
    synthetic_schedule_pages,
):

    schedule = _build_schedule_lookup(
        synthetic_schedule_pages
    )

    with pytest.raises(RuntimeError):

        _discover_completed_rounds(
            make_result_pages([1, 5]),
            schedule,
        )


# ==========================================================
# Historical metadata baseline
# ==========================================================


def test_metadata_baseline_driver_ids(synthetic_raw):

    baseline = _capture_metadata_baseline(
        synthetic_raw
    )

    assert baseline.driver_ids == frozenset({1, 2})


def test_metadata_baseline_constructor_ids(synthetic_raw):

    baseline = _capture_metadata_baseline(
        synthetic_raw
    )

    assert baseline.constructor_ids == frozenset({10})


def test_metadata_baseline_status_ids(synthetic_raw):

    baseline = _capture_metadata_baseline(
        synthetic_raw
    )

    assert baseline.status_ids == frozenset({1})


def test_empty_cumulative_metadata(synthetic_raw):

    baseline = _capture_metadata_baseline(
        synthetic_raw
    )

    cumulative = _build_cumulative_metadata(
        synthetic_raw,
        baseline,
    )

    assert cumulative.drivers.empty

    assert cumulative.constructors.empty

    assert cumulative.status.empty


def test_cumulative_metadata_retains_new_records(synthetic_raw):

    baseline = _capture_metadata_baseline(
        synthetic_raw
    )

    synthetic_raw.drivers.loc[2] = [
        3,
        "driver_c",
    ]

    synthetic_raw.constructors.loc[1] = [
        11,
        "constructor_b",
    ]

    synthetic_raw.status.loc[1] = [
        2,
        "New status",
    ]

    cumulative = _build_cumulative_metadata(
        synthetic_raw,
        baseline,
    )

    assert cumulative.drivers["driverId"].tolist() == [3]

    assert cumulative.constructors[
        "constructorId"
    ].tolist() == [11]

    assert cumulative.status["statusId"].tolist() == [2]


def test_metadata_baseline_does_not_change(synthetic_raw):

    baseline = _capture_metadata_baseline(
        synthetic_raw
    )

    synthetic_raw.drivers.loc[2] = [
        3,
        "driver_c",
    ]

    assert baseline.driver_ids == frozenset({1, 2})

    assert 3 not in baseline.driver_ids


def test_cumulative_metadata_is_independent(synthetic_raw):

    baseline = _capture_metadata_baseline(
        synthetic_raw
    )

    synthetic_raw.drivers.loc[2] = [
        3,
        "driver_c",
    ]

    cumulative = _build_cumulative_metadata(
        synthetic_raw,
        baseline,
    )

    cumulative.drivers.loc[0, "driverRef"] = "modified"

    assert synthetic_raw.drivers.loc[
        2,
        "driverRef",
    ] == "driver_c"


def test_repeated_cumulative_metadata_equivalence(synthetic_raw):

    baseline = _capture_metadata_baseline(
        synthetic_raw
    )

    synthetic_raw.drivers.loc[2] = [
        3,
        "driver_c",
    ]

    first = _build_cumulative_metadata(
        synthetic_raw,
        baseline,
    )

    second = _build_cumulative_metadata(
        synthetic_raw,
        baseline,
    )

    for name in [
        "drivers",
        "constructors",
        "status",
    ]:

        pd.testing.assert_frame_equal(
            getattr(first, name),
            getattr(second, name),
            check_exact=True,
            check_dtype=True,
        )

# ==========================================================
# Additional imports
# ==========================================================

from copy import deepcopy
from unittest.mock import patch

from pantheon.data.jolpica import (
    CacheMode,
    JolpicaClient,
)

from pantheon.data.live import (
    _remove_live_event_rows,
    _restore_prior_metadata,
    _allocate_race_ids,
    _rebuild_lookup_dictionaries,
    _allocate_metadata_ids,
    LiveSeasonObservations,
)


# ==========================================================
# Live event removal
# ==========================================================


@pytest.fixture
def synthetic_augmented_raw(synthetic_raw):

    raw = deepcopy(synthetic_raw)

    raw.races.loc[2] = [102, 2026, 1]

    raw.results.loc[2] = [102, 1, 10, 1]

    raw.qualifying.loc[2] = [102, 1, 10]

    raw.laps.loc[2] = [102, 1, 1]

    raw.drivers.loc[2] = [3, "driver_c"]

    raw.constructors.loc[1] = [
        11,
        "constructor_b",
    ]

    raw.status.loc[1] = [2, "New status"]

    return raw


def test_remove_live_race_ids(synthetic_augmented_raw):

    removed = _remove_live_event_rows(
        synthetic_augmented_raw,
        2026,
    )

    assert removed == {102}


@pytest.mark.parametrize(
    "table",
    ["races", "results", "qualifying", "laps"],
)
def test_remove_live_event_rows(
    synthetic_augmented_raw,
    table,
):

    _remove_live_event_rows(
        synthetic_augmented_raw,
        2026,
    )

    frame = getattr(
        synthetic_augmented_raw,
        table,
    )

    assert len(frame) == 2

    assert 102 not in frame["raceId"].values


@pytest.mark.parametrize(
    "table",
    ["drivers", "constructors", "status"],
)
def test_remove_live_rows_preserves_metadata(
    synthetic_augmented_raw,
    table,
):

    before = getattr(
        synthetic_augmented_raw,
        table,
    ).copy(deep=True)

    _remove_live_event_rows(
        synthetic_augmented_raw,
        2026,
    )

    pd.testing.assert_frame_equal(
        getattr(synthetic_augmented_raw, table),
        before,
        check_exact=True,
    )


def test_remove_live_rows_is_idempotent(
    synthetic_augmented_raw,
):

    first = _remove_live_event_rows(
        synthetic_augmented_raw,
        2026,
    )

    second = _remove_live_event_rows(
        synthetic_augmented_raw,
        2026,
    )

    assert first == {102}

    assert second == set()


def test_remove_absent_live_year(synthetic_raw):

    before = deepcopy(synthetic_raw)

    removed = _remove_live_event_rows(
        synthetic_raw,
        2026,
    )

    assert removed == set()

    for name in [
        "races",
        "results",
        "qualifying",
        "laps",
    ]:

        pd.testing.assert_frame_equal(
            getattr(synthetic_raw, name),
            getattr(before, name),
            check_exact=True,
        )


# ==========================================================
# Race identifier allocation
# ==========================================================


def test_first_live_race_identifiers(
    synthetic_raw,
    tmp_path,
):

    mapping = _allocate_race_ids(
        synthetic_raw,
        (1, 2, 3),
        _snapshot_paths(tmp_path, 2026),
    )

    assert mapping == {
        1: 102,
        2: 103,
        3: 104,
    }


def test_persisted_race_identifiers(
    synthetic_raw,
    tmp_path,
):

    paths = _snapshot_paths(
        tmp_path,
        2026,
    )

    paths["races"].parent.mkdir(
        parents=True,
    )

    pd.DataFrame({
        "raceId": [110, 111],
        "year": [2026, 2026],
        "round": [1, 2],
    }).to_csv(
        paths["races"],
        index=False,
    )

    mapping = _allocate_race_ids(
        synthetic_raw,
        (1, 2, 3),
        paths,
    )

    assert mapping == {
        1: 110,
        2: 111,
        3: 112,
    }


def test_race_identifier_allocation_preserves_input(
    synthetic_raw,
    tmp_path,
):

    before = synthetic_raw.races.copy(
        deep=True
    )

    _allocate_race_ids(
        synthetic_raw,
        (1, 2),
        _snapshot_paths(tmp_path, 2026),
    )

    pd.testing.assert_frame_equal(
        synthetic_raw.races,
        before,
        check_exact=True,
    )


# ==========================================================
# Metadata restoration
# ==========================================================


def test_missing_metadata_snapshots(
    synthetic_raw,
    tmp_path,
):

    before = deepcopy(synthetic_raw)

    _restore_prior_metadata(
        synthetic_raw,
        _snapshot_paths(tmp_path, 2026),
    )

    for name in [
        "drivers",
        "constructors",
        "status",
    ]:

        pd.testing.assert_frame_equal(
            getattr(synthetic_raw, name),
            getattr(before, name),
            check_exact=True,
        )


@pytest.fixture
def synthetic_metadata_paths(tmp_path):

    paths = _snapshot_paths(
        tmp_path,
        2026,
    )

    paths["drivers"].parent.mkdir(
        parents=True,
    )

    pd.DataFrame({
        "driverId": [3],
        "driverRef": ["driver_c"],
    }).to_csv(
        paths["drivers"],
        index=False,
    )

    pd.DataFrame({
        "constructorId": [11],
        "constructorRef": ["constructor_b"],
    }).to_csv(
        paths["constructors"],
        index=False,
    )

    pd.DataFrame({
        "statusId": [2],
        "status": ["New status"],
    }).to_csv(
        paths["status"],
        index=False,
    )

    return paths


def test_restore_driver_metadata(
    synthetic_raw,
    synthetic_metadata_paths,
):

    _restore_prior_metadata(
        synthetic_raw,
        synthetic_metadata_paths,
    )

    assert synthetic_raw.drivers[
        "driverId"
    ].tolist() == [1, 2, 3]


def test_restore_constructor_metadata(
    synthetic_raw,
    synthetic_metadata_paths,
):

    _restore_prior_metadata(
        synthetic_raw,
        synthetic_metadata_paths,
    )

    assert synthetic_raw.constructors[
        "constructorId"
    ].tolist() == [10, 11]


def test_restore_status_metadata(
    synthetic_raw,
    synthetic_metadata_paths,
):

    _restore_prior_metadata(
        synthetic_raw,
        synthetic_metadata_paths,
    )

    assert synthetic_raw.status[
        "statusId"
    ].tolist() == [1, 2]


def test_metadata_restoration_is_idempotent(
    synthetic_raw,
    synthetic_metadata_paths,
):

    _restore_prior_metadata(
        synthetic_raw,
        synthetic_metadata_paths,
    )

    before = deepcopy(synthetic_raw)

    _restore_prior_metadata(
        synthetic_raw,
        synthetic_metadata_paths,
    )

    for name in [
        "drivers",
        "constructors",
        "status",
    ]:

        pd.testing.assert_frame_equal(
            getattr(synthetic_raw, name),
            getattr(before, name),
            check_exact=True,
        )


# ==========================================================
# Metadata identifier allocation
# ==========================================================


@pytest.fixture
def synthetic_observations():

    return LiveSeasonObservations(
        results=pd.DataFrame({
            "driverRef": [
                "driver_a",
                "aaa_new_driver",
            ],
            "constructorRef": [
                "constructor_a",
                "aaa_new_constructor",
            ],
            "status": [
                "Finished",
                "New status",
            ],
        }),

        qualifying=pd.DataFrame({
            "driverRef": [
                "driver_a",
                "aaa_new_driver",
            ],
            "constructorRef": [
                "constructor_a",
                "aaa_new_constructor",
            ],
        }),

        laps=pd.DataFrame({
            "driverRef": [
                "driver_a",
                "aaa_new_driver",
            ],
        }),

        driver_meta={},

        constructor_meta={},
    )


def test_new_driver_identifier(
    synthetic_raw,
    synthetic_observations,
):

    identifiers = _allocate_metadata_ids(
        synthetic_raw,
        synthetic_observations,
    )

    assert identifiers.driver_ref_to_id == {
        "driver_a": 1,
        "driver_b": 2,
        "aaa_new_driver": 3,
    }

    assert identifiers.new_driver_refs == [
        "aaa_new_driver"
    ]


def test_new_constructor_identifier(
    synthetic_raw,
    synthetic_observations,
):

    identifiers = _allocate_metadata_ids(
        synthetic_raw,
        synthetic_observations,
    )

    assert identifiers.constructor_ref_to_id == {
        "constructor_a": 10,
        "aaa_new_constructor": 11,
    }

    assert identifiers.new_constructor_refs == [
        "aaa_new_constructor"
    ]


def test_new_status_identifier(
    synthetic_raw,
    synthetic_observations,
):

    identifiers = _allocate_metadata_ids(
        synthetic_raw,
        synthetic_observations,
    )

    assert identifiers.status_text_to_id == {
        "finished": 1,
        "new status": 2,
    }

    assert identifiers.unseen_statuses == [
        "New status"
    ]


def test_status_case_normalisation(
    synthetic_raw,
    synthetic_observations,
):

    synthetic_observations.results["status"] = [
        "FINISHED",
        " finished ",
    ]

    identifiers = _allocate_metadata_ids(
        synthetic_raw,
        synthetic_observations,
    )

    assert identifiers.status_text_to_id == {
        "finished": 1,
    }

    assert identifiers.unseen_statuses == []


def test_metadata_allocation_preserves_input(
    synthetic_raw,
    synthetic_observations,
):

    before = deepcopy(synthetic_raw)

    _allocate_metadata_ids(
        synthetic_raw,
        synthetic_observations,
    )

    for name in [
        "drivers",
        "constructors",
        "status",
    ]:

        pd.testing.assert_frame_equal(
            getattr(synthetic_raw, name),
            getattr(before, name),
            check_exact=True,
        )


# ==========================================================
# Lookup dictionary reconstruction
# ==========================================================


def test_rebuild_driver_lookup(
    synthetic_augmented_raw,
):

    _rebuild_lookup_dictionaries(
        synthetic_augmented_raw
    )

    assert synthetic_augmented_raw.driver_ref == {
        1: "driver_a",
        2: "driver_b",
        3: "driver_c",
    }


def test_rebuild_inverse_driver_lookup(
    synthetic_augmented_raw,
):

    _rebuild_lookup_dictionaries(
        synthetic_augmented_raw
    )

    assert synthetic_augmented_raw.driver_id == {
        "driver_a": 1,
        "driver_b": 2,
        "driver_c": 3,
    }


def test_rebuild_constructor_lookup(
    synthetic_augmented_raw,
):

    _rebuild_lookup_dictionaries(
        synthetic_augmented_raw
    )

    assert synthetic_augmented_raw.constructor_ref == {
        10: "constructor_a",
        11: "constructor_b",
    }


def test_rebuild_status_lookup(
    synthetic_augmented_raw,
):

    _rebuild_lookup_dictionaries(
        synthetic_augmented_raw
    )

    assert synthetic_augmented_raw.status_map == {
        1: "Finished",
        2: "New status",
    }


def test_driver_lookup_inverse_consistency(
    synthetic_augmented_raw,
):

    _rebuild_lookup_dictionaries(
        synthetic_augmented_raw
    )

    for driver_id, driver_ref in (
        synthetic_augmented_raw.driver_ref.items()
    ):

        assert synthetic_augmented_raw.driver_id[
            driver_ref
        ] == driver_id

# ==========================================================
# Persisted completed-round regression protection
# ==========================================================

from pantheon.config import Config

from pantheon.data.live import (
    augment_live_season,
    LiveSeasonPages,
)


@pytest.mark.parametrize(
    "persisted_rounds,available_rounds",
    [
        ([1, 2, 3], [1, 2]),
        ([1, 2, 3, 4], [1, 2]),
        ([1, 2, 3], [1, 3]),
    ],
)
def test_persisted_round_regression_rejected(
    synthetic_raw,
    synthetic_schedule_pages,
    tmp_path,
    persisted_rounds,
    available_rounds,
):

    cfg = Config(
        data_dir=str(tmp_path),
        output_dir=str(tmp_path / "output"),
        ceiling_year=2026,
    )

    paths = _snapshot_paths(
        tmp_path,
        2026,
    )

    paths["races"].parent.mkdir(
        parents=True,
    )

    pd.DataFrame({
        "raceId": [
            101 + rr
            for rr in persisted_rounds
        ],
        "year": [2026] * len(persisted_rounds),
        "round": persisted_rounds,
    }).to_csv(
        paths["races"],
        index=False,
    )

    snapshot_before = paths["races"].read_bytes()

    raw_before = deepcopy(synthetic_raw)

    pages = LiveSeasonPages(
        race_pages=synthetic_schedule_pages,
        result_pages=make_result_pages(
            available_rounds
        ),
        qualifying_pages=[],
    )

    with (
        patch(
            "pantheon.data.live._retrieve_season_pages",
            return_value=pages,
        ),

        patch(
            "pantheon.data.live._retrieve_lap_pages",
            side_effect=AssertionError(
                "Lap retrieval must not be reached"
            ),
        ) as mocked_laps,

        patch(
            "requests.sessions.Session.request",
            side_effect=AssertionError(
                "Network access forbidden"
            ),
        ),
    ):

        with JolpicaClient(
            tmp_path,
            mode=CacheMode.CACHED,
        ) as client:

            with pytest.raises(
                RuntimeError,
                match=(
                    "Previously persisted completed "
                    "rounds are missing"
                ),
            ):

                augment_live_season(
                    synthetic_raw,
                    cfg,
                    client,
                    write_snapshot=True,
                )

        mocked_laps.assert_not_called()

    assert paths["races"].read_bytes() == (
        snapshot_before
    )

    for name in [
        "races",
        "drivers",
        "results",
        "qualifying",
        "laps",
        "constructors",
        "status",
    ]:

        pd.testing.assert_frame_equal(
            getattr(synthetic_raw, name),
            getattr(raw_before, name),
            check_exact=True,
        )

    for name in [
        "driver_ref",
        "driver_id",
        "constructor_ref",
        "status_map",
    ]:

        assert getattr(synthetic_raw, name) == (
            getattr(raw_before, name)
        )