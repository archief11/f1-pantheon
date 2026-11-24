"""Live-season integration tests against the frozen R21 benchmark."""

from copy import deepcopy
from hashlib import sha256
from shutil import copytree
from unittest.mock import patch
import warnings

import pandas as pd
import pytest

from pantheon.config import (
    ProjectPaths,
    historical_config,
    live_config,
)

from pantheon.data.ergast import load_raw_tables

from pantheon.data.jolpica import (
    CacheMode,
    JolpicaClient,
)

from pantheon.data.augmentation import augment_2025

from pantheon.data.corrections import (
    apply_miami_qualifying_correction,
)

from pantheon.data.live import (
    augment_live_season,
    _snapshot_paths,
    _build_cumulative_metadata,
)


# ==========================================================
# Benchmark configuration
# ==========================================================

PATHS = ProjectPaths.discover()

BENCHMARK = PATHS.benchmarks_dir / "v2.2-live-r21"

CACHE_2025 = BENCHMARK / "jolpica_cache" / "2025"

CACHE_LIVE = BENCHMARK / "jolpica_cache" / "2026_live"

REFERENCE_RAW = BENCHMARK / "deterministic_inputs" / "raw"

TABLE_NAMES = [
    "races",
    "drivers",
    "results",
    "laps",
    "qualifying",
    "constructors",
    "status",
]

LOOKUP_NAMES = [
    "driver_ref",
    "driver_id",
    "constructor_ref",
    "status_map",
]

COVERAGE_NAMES = [
    "summary",
    "races",
    "drivers",
    "constructors",
]

pytestmark = pytest.mark.skipif(
    not (
        CACHE_2025.is_dir()
        and CACHE_LIVE.is_dir()
        and all(
            (REFERENCE_RAW / f"{name}.pkl").is_file()
            for name in TABLE_NAMES
        )
    ),
    reason="Local Round 21 benchmark unavailable",
)


# ==========================================================
# Helpers
# ==========================================================


def directory_hashes(directory):

    return {
        str(path.relative_to(directory)):
            sha256(path.read_bytes()).hexdigest()

        for path in directory.rglob("*")

        if path.is_file()
    }


def assert_raw_equivalence(actual, expected):

    for name in TABLE_NAMES:

        pd.testing.assert_frame_equal(
            getattr(actual, name),
            getattr(expected, name),
            check_exact=True,
            check_dtype=True,
        )

    for name in LOOKUP_NAMES:

        assert getattr(actual, name) == (
            getattr(expected, name)
        )


def assert_result_equivalence(actual, expected):

    assert actual.year == expected.year

    assert actual.completed_rounds == (
        expected.completed_rounds
    )

    assert actual.race_id_by_round == (
        expected.race_id_by_round
    )

    assert actual.metadata_baseline == (
        expected.metadata_baseline
    )

    assert actual.unknown_circuit_refs == (
        expected.unknown_circuit_refs
    )

    pd.testing.assert_frame_equal(
        actual.schedule,
        expected.schedule,
        check_exact=True,
        check_dtype=True,
    )

    for name in COVERAGE_NAMES:

        pd.testing.assert_frame_equal(
            getattr(actual.coverage, name),
            getattr(expected.coverage, name),
            check_exact=True,
            check_dtype=True,
        )


def run_augmentation(
    raw,
    cache_dir=CACHE_LIVE,
    *,
    mode=CacheMode.OFFLINE,
    write_snapshot=False,
    previous_result=None,
):

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message="Unknown live circuit references: madring",
            category=RuntimeWarning,
        )

        with JolpicaClient(
            cache_dir,
            mode=mode,
        ) as client:

            return augment_live_season(
                raw,
                live_config(PATHS, live_year=2026),
                client,
                refresh=False,
                write_snapshot=write_snapshot,
                previous_result=previous_result,
            )


# ==========================================================
# Fixtures
# ==========================================================


@pytest.fixture(scope="module", autouse=True)
def protect_frozen_caches():

    before_2025 = directory_hashes(CACHE_2025)

    before_live = directory_hashes(CACHE_LIVE)

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError(
            "Network access forbidden in regression tests"
        ),
    ):

        yield

    assert directory_hashes(CACHE_2025) == before_2025

    assert directory_hashes(CACHE_LIVE) == before_live


@pytest.fixture(scope="module")
def historical_raw():

    cfg = historical_config(PATHS)

    raw = load_raw_tables(cfg)

    with JolpicaClient(
        CACHE_2025,
        mode=CacheMode.OFFLINE,
    ) as client:

        augment_2025(
            raw,
            cfg,
            client,
            use_snapshot=True,
            write_snapshot=False,
            refresh=False,
        )

    assert apply_miami_qualifying_correction(raw) == 20

    assert raw.races["year"].max() == 2025

    return raw


@pytest.fixture(scope="module")
def augmented_dataset(historical_raw):

    raw = deepcopy(historical_raw)

    result = run_augmentation(raw)

    return raw, result


@pytest.fixture
def temporary_live_cache(tmp_path):

    destination = tmp_path / "2026_live"

    copytree(
        CACHE_LIVE,
        destination,
    )

    return destination


# ==========================================================
# Exact frozen raw table equivalence
# ==========================================================


@pytest.mark.parametrize("name", TABLE_NAMES)
def test_frozen_raw_table_equivalence(
    augmented_dataset,
    name,
):

    raw, _ = augmented_dataset

    expected = pd.read_pickle(
        REFERENCE_RAW / f"{name}.pkl"
    )

    pd.testing.assert_frame_equal(
        getattr(raw, name),
        expected,
        check_exact=True,
        check_dtype=True,
    )


# ==========================================================
# Season progress and identifier stability
# ==========================================================


def test_round_21_season_progress(augmented_dataset):

    _, result = augmented_dataset

    assert result.year == 2026

    assert result.completed_rounds == tuple(
        range(1, 22)
    )

    assert result.completed_grands_prix == 21

    assert result.scheduled_grands_prix == 23

    assert result.latest_completed_round == 21

    assert result.season_fraction == 21 / 23


def test_round_21_race_identifiers(augmented_dataset):

    _, result = augmented_dataset

    assert result.race_id_by_round == {
        rr: 1168 + rr
        for rr in range(1, 22)
    }


def test_future_schedule_rows(augmented_dataset):

    _, result = augmented_dataset

    future = result.schedule.loc[
        ~result.schedule["completed"]
    ]

    assert future["round"].tolist() == [22, 23]

    assert future["raceId"].isna().all()


def test_round_21_driver_identifiers(augmented_dataset):

    raw, _ = augmented_dataset

    assert raw.driver_id["arvid_lindblad"] == 866

    assert raw.driver_id["rafael_camara"] == 867

    assert raw.driver_id["ryo_hirakawa"] == 868


def test_round_21_constructor_identifiers(
    augmented_dataset,
):

    raw, _ = augmented_dataset

    assert raw.constructor_ref[216] == "audi"

    assert raw.constructor_ref[217] == "cadillac"


def test_round_21_unknown_circuit(augmented_dataset):

    _, result = augmented_dataset

    assert result.unknown_circuit_refs == ("madring",)


def test_round_21_complete_race_coverage(
    augmented_dataset,
):

    _, result = augmented_dataset

    coverage = result.coverage.races

    assert len(coverage) == 21

    assert coverage[
        [
            "has_results",
            "has_qualifying",
            "has_laps",
        ]
    ].all().all()


def test_round_21_metadata_baseline(
    augmented_dataset,
):

    _, result = augmented_dataset

    baseline = result.metadata_baseline

    assert len(baseline.driver_ids) == 864

    assert len(baseline.constructor_ids) == 212

    assert len(baseline.status_ids) == 141


def test_round_21_cumulative_metadata(
    augmented_dataset,
):

    raw, result = augmented_dataset

    cumulative = _build_cumulative_metadata(
        raw,
        result.metadata_baseline,
    )

    assert set(cumulative.drivers["driverId"]) == {
        866,
        867,
        868,
    }

    assert set(
        cumulative.constructors["constructorId"]
    ) == {
        216,
        217,
    }

    assert cumulative.status.empty


# ==========================================================
# Repeated offline augmentation
# ==========================================================


def test_repeated_offline_augmentation(
    augmented_dataset,
):

    original_raw, original_result = augmented_dataset

    raw = deepcopy(original_raw)

    previous = deepcopy(original_result)

    for _ in range(2):

        result = run_augmentation(
            raw,
            previous_result=previous,
        )

        assert_raw_equivalence(
            raw,
            original_raw,
        )

        assert_result_equivalence(
            result,
            original_result,
        )

        previous = result


# ==========================================================
# Persistent snapshot lifecycle
# ==========================================================


def test_persistent_snapshot_lifecycle(
    historical_raw,
    augmented_dataset,
    temporary_live_cache,
):

    expected_raw, expected_result = augmented_dataset

    raw = deepcopy(historical_raw)

    result = run_augmentation(
        raw,
        temporary_live_cache,
        mode=CacheMode.CACHED,
        write_snapshot=True,
    )

    assert_raw_equivalence(
        raw,
        expected_raw,
    )

    assert_result_equivalence(
        result,
        expected_result,
    )

    paths = _snapshot_paths(
        temporary_live_cache,
        2026,
    )

    expected_counts = {
        "races": 21,
        "results": 462,
        "qualifying": 457,
        "laps": 24524,
        "drivers": 3,
        "constructors": 2,
        "status": 0,
    }

    for name, count in expected_counts.items():

        assert paths[name].is_file()

        assert len(
            pd.read_csv(paths[name])
        ) == count

    before = directory_hashes(
        temporary_live_cache
    )

    # Reconstruct without any previous live result.

    restored_raw = deepcopy(historical_raw)

    restored_result = run_augmentation(
        restored_raw,
        temporary_live_cache,
    )

    assert_raw_equivalence(
        restored_raw,
        expected_raw,
    )

    assert_result_equivalence(
        restored_result,
        expected_result,
    )

    assert directory_hashes(
        temporary_live_cache
    ) == before

    # Persist the reconstructed dataset again.

    repeated_result = run_augmentation(
        restored_raw,
        temporary_live_cache,
        mode=CacheMode.CACHED,
        write_snapshot=True,
        previous_result=restored_result,
    )

    assert_raw_equivalence(
        restored_raw,
        expected_raw,
    )

    assert_result_equivalence(
        repeated_result,
        expected_result,
    )

    assert directory_hashes(
        temporary_live_cache
    ) == before


# ==========================================================
# Failure protection
# ==========================================================


@pytest.mark.parametrize(
    "function_name",
    [
        "_retrieve_season_pages",
        "_build_live_tables",
        "_validate_live_season",
    ],
)
def test_operational_failure_preserves_raw(
    augmented_dataset,
    function_name,
):

    original_raw, original_result = augmented_dataset

    raw = deepcopy(original_raw)

    previous = deepcopy(original_result)

    identities = {
        name: id(getattr(raw, name))
        for name in TABLE_NAMES + LOOKUP_NAMES
    }

    with patch(
        f"pantheon.data.live.{function_name}",
        side_effect=RuntimeError(
            "Synthetic operational failure"
        ),
    ) as mocked:

        with pytest.raises(
            RuntimeError,
            match="Synthetic operational failure",
        ):

            run_augmentation(
                raw,
                previous_result=previous,
            )

        mocked.assert_called_once()

    assert_raw_equivalence(
        raw,
        original_raw,
    )

    assert_result_equivalence(
        previous,
        original_result,
    )

    for name, identity in identities.items():

        assert id(getattr(raw, name)) == identity


def test_snapshot_failure_preserves_raw(
    augmented_dataset,
    temporary_live_cache,
):

    original_raw, original_result = augmented_dataset

    raw = deepcopy(original_raw)

    previous = deepcopy(original_result)

    before = directory_hashes(
        temporary_live_cache
    )

    with patch(
        "pantheon.data.live._write_live_snapshot",
        side_effect=OSError(
            "Synthetic snapshot failure"
        ),
    ) as mocked:

        with pytest.raises(
            OSError,
            match="Synthetic snapshot failure",
        ):

            run_augmentation(
                raw,
                temporary_live_cache,
                mode=CacheMode.CACHED,
                write_snapshot=True,
                previous_result=previous,
            )

        mocked.assert_called_once()

    assert_raw_equivalence(
        raw,
        original_raw,
    )

    assert_result_equivalence(
        previous,
        original_result,
    )

    assert directory_hashes(
        temporary_live_cache
    ) == before