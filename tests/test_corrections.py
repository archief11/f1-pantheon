"""Regression tests for the Miami qualifying correction."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pantheon.data.corrections import (
    MIAMI_FIA_TIMES, apply_miami_qualifying_correction,
)

REFERENCE = (Path(__file__).resolve().parents[1] / 'benchmarks'
             / 'v2.2-live-r21' / 'deterministic_inputs' / 'raw')
SESSIONS = ['q1', 'q2', 'q3']

@pytest.fixture
def raw():
    drivers = pd.DataFrame({'driverId': range(100, 120),
                            'driverRef': list(MIAMI_FIA_TIMES)})
    races = pd.DataFrame({'raceId': [42, 43], 'year': [2025, 2025], 'round': [6, 7]})
    qualifying = pd.DataFrame([
        {'qualifyId': i, 'raceId': race, 'driverId': driver,
         'constructorId': 1, 'position': j+1,
         'q1': None, 'q2': None, 'q3': None}
        for i, (race, j, driver) in enumerate(
            (race, j, driver) for race in [42, 43]
            for j, driver in enumerate(drivers.driverId))
    ])
    return SimpleNamespace(races=races, drivers=drivers, qualifying=qualifying)


def test_patch_count(raw):
    assert apply_miami_qualifying_correction(raw) == 20


def test_session_counts(raw):
    apply_miami_qualifying_correction(raw)
    assert raw.qualifying.loc[raw.qualifying.raceId == 42, SESSIONS].count().tolist() == [20, 15, 10]


def test_known_times(raw):
    apply_miami_qualifying_correction(raw)
    row = raw.qualifying.loc[(raw.qualifying.raceId == 42) & (raw.qualifying.driverId == 100)].iloc[0]
    assert row[SESSIONS].tolist() == ['1:26.870', '1:26.643', '1:26.204']


def test_other_races_unchanged(raw):
    before = raw.qualifying.loc[raw.qualifying.raceId != 42].copy()
    apply_miami_qualifying_correction(raw)
    assert_frame_equal(raw.qualifying.loc[raw.qualifying.raceId != 42], before, check_exact=True)


def test_metadata_unchanged(raw):
    before = raw.qualifying.drop(columns=SESSIONS).copy()
    races = raw.races.copy()
    drivers = raw.drivers.copy()
    apply_miami_qualifying_correction(raw)
    assert_frame_equal(raw.qualifying.drop(columns=SESSIONS), before, check_exact=True)
    assert_frame_equal(raw.races, races, check_exact=True)
    assert_frame_equal(raw.drivers, drivers, check_exact=True)


def test_idempotence(raw):
    apply_miami_qualifying_correction(raw)
    before = raw.qualifying.copy()
    apply_miami_qualifying_correction(raw)
    assert_frame_equal(raw.qualifying, before, check_exact=True)


@pytest.mark.parametrize('fault', ['missing_race', 'duplicate_race', 'missing_driver', 'missing_row', 'duplicate_row', 'extra_timed_row'])
def test_invalid_inputs_leave_table_unchanged(raw, fault):
    if fault == 'missing_race':
        raw.races = raw.races.iloc[1:]
    elif fault == 'duplicate_race':
        raw.races = pd.concat([raw.races, raw.races.iloc[[0]]], ignore_index=True)
    elif fault == 'missing_driver':
        raw.drivers = raw.drivers.iloc[:-1]
    elif fault == 'missing_row':
        raw.qualifying = raw.qualifying.drop(index=19)
    elif fault == 'duplicate_row':
        raw.qualifying = pd.concat([raw.qualifying, raw.qualifying.iloc[[19]]], ignore_index=True)
    else:
        extra = raw.qualifying.iloc[[0]].copy()
        extra['driverId'] = 999
        extra['q1'] = '1:30.000'
        raw.qualifying = pd.concat([raw.qualifying, extra], ignore_index=True)
    before = raw.qualifying.copy(deep=True)
    with pytest.raises(RuntimeError):
        apply_miami_qualifying_correction(raw)
    assert_frame_equal(raw.qualifying, before, check_exact=True)


@pytest.mark.skipif(not REFERENCE.is_dir(), reason='Local Round 21 benchmark unavailable')
def test_reconstruct_frozen_miami_times():
    # These pickles are trusted local reference artefacts only.
    raw = SimpleNamespace(**{name: pd.read_pickle(REFERENCE / f'{name}.pkl')
                             for name in ['races', 'drivers', 'qualifying']})
    expected = raw.qualifying.copy(deep=True)
    race_id = raw.races.loc[(raw.races.year == 2025) & (raw.races['round'] == 6), 'raceId'].iloc[0]
    mask = raw.qualifying.raceId == race_id
    raw.qualifying.loc[mask, SESSIONS] = np.nan
    assert apply_miami_qualifying_correction(raw) == 20
    assert_frame_equal(raw.qualifying, expected, check_exact=True)
