import hashlib

from unittest.mock import patch

import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

from pantheon.config import ProjectPaths, historical_config
from pantheon.data.ergast import load_raw_tables
from pantheon.data.jolpica import CacheMode, JolpicaClient
from pantheon.data.augmentation import augment_2025
from pantheon.data.corrections import (
    apply_miami_qualifying_correction,
)


PATHS = ProjectPaths.discover()

BENCHMARK = PATHS.benchmarks_dir / "v2.2-live-r21"

REFERENCE_CACHE = BENCHMARK / "jolpica_cache" / "2025"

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

EXPECTED_SHAPES = {
    "races": (1149, 18),
    "drivers": (864, 9),
    "results": (27164, 18),
    "laps": (615738, 6),
    "qualifying": (10973, 9),
    "constructors": (212, 5),
    "status": (141, 2),
}

pytestmark = pytest.mark.skipif(
    not REFERENCE_CACHE.is_dir()
    or not REFERENCE_RAW.is_dir(),
    reason="Local Round 21 augmentation benchmarks unavailable",
)


def fingerprint(directory):
    return {
        str(path.relative_to(directory)):
            hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.fixture(scope="module")
def reconstructed():

    cfg = historical_config(PATHS)

    before = fingerprint(REFERENCE_CACHE)

    raw_csv = load_raw_tables(cfg)
    raw_json = load_raw_tables(cfg)

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError("Network access forbidden"),
    ):
        with JolpicaClient(
            REFERENCE_CACHE,
            mode=CacheMode.OFFLINE,
        ) as client:

            coverage_csv = augment_2025(
                raw_csv,
                cfg,
                client,
                use_snapshot=True,
                write_snapshot=False,
                refresh=False,
            )

            coverage_json = augment_2025(
                raw_json,
                cfg,
                client,
                use_snapshot=False,
                write_snapshot=False,
                refresh=False,
            )

    patched_csv = apply_miami_qualifying_correction(
        raw_csv
    )

    patched_json = apply_miami_qualifying_correction(
        raw_json
    )

    after = fingerprint(REFERENCE_CACHE)

    return {
        "csv": raw_csv,
        "json": raw_json,
        "coverage_csv": coverage_csv,
        "coverage_json": coverage_json,
        "patched_csv": patched_csv,
        "patched_json": patched_json,
        "cache_before": before,
        "cache_after": after,
    }


@pytest.fixture(scope="module")
def frozen_reference():

    return {
        name: pd.read_pickle(
            REFERENCE_RAW / f"{name}.pkl"
        )
        for name in TABLE_NAMES
    }


@pytest.mark.parametrize("name", TABLE_NAMES)
def test_augmented_table_dimensions(reconstructed, name):

    assert (
        getattr(reconstructed["csv"], name).shape
        == EXPECTED_SHAPES[name]
    )

    assert (
        getattr(reconstructed["json"], name).shape
        == EXPECTED_SHAPES[name]
    )


@pytest.mark.parametrize("name", TABLE_NAMES)
def test_csv_json_table_equivalence(reconstructed, name):

    assert_frame_equal(
        getattr(reconstructed["json"], name),
        getattr(reconstructed["csv"], name),
        check_exact=True,
    )


@pytest.mark.parametrize("name", LOOKUP_NAMES)
def test_lookup_equivalence(reconstructed, name):

    assert (
        getattr(reconstructed["csv"], name)
        == getattr(reconstructed["json"], name)
    )


def test_coverage_equivalence(reconstructed):

    assert_frame_equal(
        reconstructed["coverage_csv"],
        reconstructed["coverage_json"],
        check_exact=True,
    )


@pytest.mark.parametrize(
    "table, expected_rows",
    [
        ("races", 24),
        ("results", 479),
        ("qualifying", 479),
        ("lap_times", 26657),
    ],
)
def test_complete_2025_coverage(
    reconstructed,
    table,
    expected_rows,
):

    coverage = reconstructed["coverage_json"]

    row = coverage.loc[
        coverage["table"] == table
    ]

    assert len(row) == 1
    assert row["rows_2025"].iloc[0] == expected_rows
    assert row["races_covered"].iloc[0] == 24


def test_year_coverage(reconstructed):

    races = reconstructed["json"].races

    assert races["year"].min() == 1950
    assert races["year"].max() == 2025
    assert (races["year"] == 2025).sum() == 24


def test_miami_correction_integration(reconstructed):

    assert reconstructed["patched_csv"] == 20
    assert reconstructed["patched_json"] == 20


def test_frozen_cache_integrity(reconstructed):

    assert len(reconstructed["cache_before"]) == 297

    assert (
        reconstructed["cache_before"]
        == reconstructed["cache_after"]
    )


def test_historical_results_deduplication(reconstructed):

    original = load_raw_tables(
        historical_config(PATHS)
    )

    keys = [
        "raceId",
        "driverId",
        "constructorId",
    ]

    duplicate_count = original.results.duplicated(
        subset=keys,
        keep="first",
    ).sum()

    assert duplicate_count == 74

    augmented = reconstructed["json"].results

    assert len(augmented) == (
        len(original.results) + 479 - duplicate_count
    )

    assert not augmented.duplicated(
        subset=keys
    ).any()


@pytest.mark.parametrize(
    "driver, expected_number",
    [
        ("antonelli", 12),
        ("bortoleto", 5),
        ("hadjar", 6),
    ],
)
def test_new_driver_number_representation(
    reconstructed,
    driver,
    expected_number,
):

    drivers = reconstructed["json"].drivers

    values = drivers.loc[
        drivers["driverRef"] == driver,
        "number",
    ]

    assert len(values) == 1

    value = values.iloc[0]

    assert isinstance(value, int)
    assert value == expected_number


@pytest.mark.parametrize(
    "table, column, expected_missing",
    [
        ("results", "time", 60),
        ("qualifying", "q1", 7),
        ("qualifying", "q2", 127),
        ("qualifying", "q3", 243),
    ],
)
def test_missing_value_representation(
    reconstructed,
    table,
    column,
    expected_missing,
):

    raw = reconstructed["json"]

    race_ids = set(
        raw.races.loc[
            raw.races["year"] == 2025,
            "raceId",
        ]
    )

    frame = getattr(raw, table)

    values = frame.loc[
        frame["raceId"].isin(race_ids),
        column,
    ]

    assert values.isna().sum() == expected_missing
    assert not (values == "").any()
    assert not (values == chr(92) + "N").any()


@pytest.mark.parametrize("name", TABLE_NAMES)
def test_frozen_reference_equivalence(
    reconstructed,
    frozen_reference,
    name,
):

    actual = getattr(reconstructed["json"], name)

    expected = frozen_reference[name]

    historical_race_ids = set(
        frozen_reference["races"].loc[
            frozen_reference["races"]["year"] <= 2025,
            "raceId",
        ]
    )

    metadata_keys = {
        "drivers": "driverId",
        "constructors": "constructorId",
        "status": "statusId",
    }

    if name in [
        "races",
        "results",
        "laps",
        "qualifying",
    ]:

        expected = expected.loc[
            expected["raceId"].isin(historical_race_ids)
        ].copy()

    else:

        key = metadata_keys[name]

        expected = expected.loc[
            expected[key].isin(actual[key])
        ].copy()

    # Reverse the dtype promotion introduced by the
    # missing circuit identifier in the 2026 season.
    if name == "races":

        circuit_ids = expected["circuitId"]

        assert circuit_ids.notna().all()
        assert (circuit_ids % 1 == 0).all()

        expected["circuitId"] = circuit_ids.astype(
            "int64"
        )

    assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_exact=True,
    )