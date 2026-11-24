
"""Regression tests for historical Ergast data ingestion."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pantheon.config import historical_config, live_config
from pantheon.data.ergast import RawTables, load_raw_tables


# ------------------------------------------------------------------
# Historical dataset reference
# ------------------------------------------------------------------

TABLE_FILES = {
    "races": "races.csv",
    "drivers": "drivers.csv",
    "results": "results.csv",
    "laps": "lap_times.csv",
    "qualifying": "qualifying.csv",
    "constructors": "constructors.csv",
    "status": "status.csv",
}

EXPECTED_SHAPES = {
    "races": (1125, 18),
    "drivers": (861, 9),
    "results": (26759, 18),
    "laps": (589081, 6),
    "qualifying": (10494, 9),
    "constructors": (212, 5),
    "status": (139, 2),
}


@pytest.fixture(scope="module")
def cfg():
    return historical_config()


@pytest.fixture(scope="module")
def raw(cfg):
    return load_raw_tables(cfg)


# ------------------------------------------------------------------
# Container and table integrity
# ------------------------------------------------------------------

def test_raw_tables_type(raw):
    assert isinstance(raw, RawTables)


@pytest.mark.parametrize("name", TABLE_FILES)
def test_table_dimensions(raw, name):
    table = getattr(raw, name)

    assert isinstance(table, pd.DataFrame)
    assert table.shape == EXPECTED_SHAPES[name]


@pytest.mark.parametrize("name", TABLE_FILES)
def test_table_matches_source_csv(raw, cfg, name):
    expected = pd.read_csv(
        Path(cfg.data_dir) / TABLE_FILES[name]
    )

    actual = getattr(raw, name)

    assert_frame_equal(
        actual,
        expected,
        check_dtype=True,
        check_exact=True,
        check_like=False,
    )


# ------------------------------------------------------------------
# Historical coverage
# ------------------------------------------------------------------

def test_historical_data_coverage(raw):
    assert raw.races["year"].min() == 1950
    assert raw.races["year"].max() == 2024


def test_ingestion_independent_of_model_window(raw):
    live_raw = load_raw_tables(live_config())

    for name in TABLE_FILES:
        assert_frame_equal(
            getattr(raw, name),
            getattr(live_raw, name),
            check_exact=True,
        )


# ------------------------------------------------------------------
# Lookup dictionary equivalence
# ------------------------------------------------------------------

def test_driver_ref_lookup(raw):
    expected = dict(
        zip(
            raw.drivers["driverId"],
            raw.drivers["driverRef"],
        )
    )

    assert raw.driver_ref == expected
    assert len(raw.driver_ref) == 861


def test_driver_id_lookup(raw):
    expected = dict(
        zip(
            raw.drivers["driverRef"],
            raw.drivers["driverId"],
        )
    )

    assert raw.driver_id == expected
    assert len(raw.driver_id) == 861


def test_driver_lookup_roundtrip(raw):
    for driver_id, driver_ref in raw.driver_ref.items():
        assert raw.driver_id[driver_ref] == driver_id


def test_constructor_ref_lookup(raw):
    expected = dict(
        zip(
            raw.constructors["constructorId"],
            raw.constructors["constructorRef"],
        )
    )

    assert raw.constructor_ref == expected
    assert len(raw.constructor_ref) == 212


def test_status_lookup(raw):
    expected = dict(
        zip(
            raw.status["statusId"],
            raw.status["status"],
        )
    )

    assert raw.status_map == expected
    assert len(raw.status_map) == 139


@pytest.mark.parametrize(
    "driver_ref, expected_id",
    [
        ("senna", 102),
        ("michael_schumacher", 30),
        ("max_verstappen", 830),
    ],
)
def test_known_driver_identifiers(raw, driver_ref, expected_id):
    assert raw.driver_id[driver_ref] == expected_id
    assert raw.driver_ref[expected_id] == driver_ref


# ------------------------------------------------------------------
# Failure handling and state independence
# ------------------------------------------------------------------

def test_missing_dataset(cfg, tmp_path):
    missing_cfg = replace(
        cfg,
        data_dir=str(tmp_path),
    )

    with pytest.raises(FileNotFoundError):
        load_raw_tables(missing_cfg)


def test_independent_loads(raw, cfg):
    another = load_raw_tables(cfg)

    assert another is not raw

    for name in TABLE_FILES:
        assert getattr(another, name) is not getattr(raw, name)

    for name in (
        "driver_ref",
        "driver_id",
        "constructor_ref",
        "status_map",
    ):
        assert getattr(another, name) is not getattr(raw, name)
