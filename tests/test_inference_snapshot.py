"""Regression tests for deterministic live snapshot identity."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pantheon.config import ProjectPaths
from pantheon.inference.snapshot import (
    LiveSnapshot,
    MODERN_TABLE_NAMES,
    SNAPSHOT_TABLE_NAMES,
    _update_dataframe_hash,
    build_live_snapshot,
    compute_snapshot_hash,
)
from pantheon.model.indexing import IndexedObservations

from test_model_builder_regression import (
    frozen_config,
    frozen_features,
    frozen_index,
    frozen_observations,
    reference_features,
)


PATHS = ProjectPaths.discover()
REFERENCE = PATHS.benchmarks_dir / "v2.2-live-r21"
FROZEN = REFERENCE / "deterministic_inputs"
EXPECTED_HASH = "eadad3c999d3"
EXPECTED_TAG = "through_r21_21gp_eadad3c999d3"

EXPECTED_RACE_IDS = tuple(range(1169, 1190))


@pytest.fixture(scope="module")
def snapshot_races():
    return pd.read_pickle(FROZEN / "raw" / "races.pkl")


def frame_hash(frame, label="test"):
    hasher = hashlib.sha256()
    _update_dataframe_hash(hasher, label, frame)
    return hasher.hexdigest()


def legacy_reference_hash(observations, index):
    """Independent transcription of Stage 32H-B digest construction."""

    hasher = hashlib.sha256()

    for label in (
        "pace_contrast",
        "pace_level",
        "q_contrast",
        "q1_level",
        "hist_quali",
        "hist_race",
    ):
        df = getattr(observations, label)
        hasher.update(label.encode("utf-8"))
        columns = sorted(df.columns.tolist())
        x = df[columns].copy().reset_index(drop=True)

        for col in x.columns:
            if x[col].dtype == object:
                x[col] = x[col].astype("string").fillna("<NA>")

        hasher.update(json.dumps(columns).encode("utf-8"))
        row_hash = np.sort(
            pd.util.hash_pandas_object(
                x, index=False
            ).to_numpy(dtype=np.uint64)
        )
        hasher.update(row_hash.tobytes())

    hasher.update(
        (
            f"driver_states={len(index.active_driver_years)};"
            f"constructor_states={len(index.active_constructor_years)};"
            "familiarity=memory_20gp;"
            "half_life=20"
        ).encode("utf-8")
    )

    return hasher.hexdigest()[:12]


def test_snapshot_table_order():
    assert SNAPSHOT_TABLE_NAMES == (
        "pace_contrast",
        "pace_level",
        "q_contrast",
        "q1_level",
        "hist_quali",
        "hist_race",
    )


def test_frozen_r21_snapshot(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    snapshot = build_live_snapshot(
        frozen_observations,
        frozen_index,
        snapshot_races,
        cfg=frozen_config,
    )

    reference_hash = legacy_reference_hash(
        frozen_observations,
        frozen_index,
    )

    print("Legacy reference hash:", reference_hash)
    print("Modular snapshot hash:", snapshot.snapshot_hash)
    print("Modular snapshot tag:", snapshot.snapshot_tag)
    print("Modelled race IDs:", snapshot.race_ids)
    print("Completed races:", snapshot.completed_races)
    print("Latest round:", snapshot.latest_round)

    assert snapshot.snapshot_hash == reference_hash
    assert snapshot.snapshot_hash == EXPECTED_HASH
    assert snapshot.snapshot_tag == EXPECTED_TAG
    assert snapshot.year == 2026
    assert snapshot.completed_races == 21
    assert snapshot.latest_round == 21
    assert snapshot.race_ids == EXPECTED_RACE_IDS


def test_accepted_manifest_identity(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    path = REFERENCE / (
        "joint_driver_car_v2_1_1982_2026_LIVE_"
        + EXPECTED_TAG
        + "_manifest.json"
    )

    manifest = json.loads(path.read_text(encoding="utf-8"))

    snapshot = build_live_snapshot(
        frozen_observations,
        frozen_index,
        snapshot_races,
        cfg=frozen_config,
    )

    assert snapshot.year == manifest["ceiling_year"]
    assert snapshot.snapshot_hash == manifest["snapshot_hash"]
    assert snapshot.completed_races == manifest["completed_2026_races"]
    assert snapshot.latest_round == manifest["latest_completed_round"]
    assert list(snapshot.race_ids) == manifest["modelled_2026_race_ids"]


def test_snapshot_immutable():
    snapshot = LiveSnapshot(2026, (1, 2), 2, EXPECTED_HASH)

    with pytest.raises(FrozenInstanceError):
        snapshot.year = 2027

    with pytest.raises(FrozenInstanceError):
        snapshot.race_ids = (1,)


@pytest.mark.parametrize(
    "changes,exception",
    [
        ({"year": 2025}, ValueError),
        ({"year": True}, TypeError),
        ({"year": 2026.0}, TypeError),
        ({"race_ids": ()}, ValueError),
        ({"race_ids": [1, 2]}, TypeError),
        ({"race_ids": (2, 1)}, ValueError),
        ({"race_ids": (1, 1)}, ValueError),
        ({"race_ids": (0, 1)}, ValueError),
        ({"race_ids": (True, 2)}, TypeError),
        ({"race_ids": (1.0, 2)}, TypeError),
        ({"latest_round": 1}, ValueError),
        ({"latest_round": True}, TypeError),
        ({"latest_round": 2.0}, TypeError),
        ({"snapshot_hash": "abc"}, ValueError),
        ({"snapshot_hash": "EADAD3C999D3"}, ValueError),
        ({"snapshot_hash": "zzzzzzzzzzzz"}, ValueError),
        ({"snapshot_hash": 123}, TypeError),
    ],
)
def test_invalid_snapshot_identity(changes, exception):
    values = {
        "year": 2026,
        "race_ids": (1, 2),
        "latest_round": 2,
        "snapshot_hash": EXPECTED_HASH,
    }
    values.update(changes)

    with pytest.raises(exception):
        LiveSnapshot(**values)


def test_snapshot_round_formatting():
    assert LiveSnapshot(
        2026, (1,), 1, EXPECTED_HASH
    ).snapshot_tag == f"through_r01_1gp_{EXPECTED_HASH}"

    assert LiveSnapshot(
        2026, (1, 3), 3, EXPECTED_HASH
    ).snapshot_tag == f"through_r03_2gp_{EXPECTED_HASH}"


@pytest.fixture
def example_frame():
    return pd.DataFrame({
        "raceId": [1, 2, 3],
        "y": [0.1, -0.2, 0.3],
        "driver": ["a", None, "b"],
    })


def test_hash_row_order_independent(example_frame):
    assert frame_hash(example_frame) == frame_hash(
        example_frame.iloc[::-1]
    )


def test_hash_column_order_independent(example_frame):
    assert frame_hash(example_frame) == frame_hash(
        example_frame[["driver", "y", "raceId"]]
    )


def test_hash_index_independent(example_frame):
    changed = example_frame.copy()
    changed.index = [100, 200, 300]

    assert frame_hash(example_frame) == frame_hash(changed)


def test_hash_duplicate_rows_retained(example_frame):
    changed = pd.concat(
        [example_frame, example_frame.iloc[[0]]],
        ignore_index=True,
    )

    assert frame_hash(example_frame) != frame_hash(changed)


def test_hash_label_matters(example_frame):
    assert frame_hash(example_frame, "a") != frame_hash(example_frame, "b")


def test_hash_additional_column_matters(example_frame):
    changed = example_frame.assign(extra=1)

    assert frame_hash(example_frame) != frame_hash(changed)


def test_hash_removed_column_matters(example_frame):
    changed = example_frame.drop(columns="driver")

    assert frame_hash(example_frame) != frame_hash(changed)


def test_hash_object_missing_normalization(example_frame):
    changed = example_frame.copy()
    changed.loc[1, "driver"] = "<NA>"

    assert frame_hash(example_frame) == frame_hash(changed)


def test_hash_input_unchanged(example_frame):
    before = example_frame.copy(deep=True)
    frame_hash(example_frame)

    pd.testing.assert_frame_equal(
        example_frame,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "frame,exception",
    [
        (pd.DataFrame(), ValueError),
        (pd.DataFrame([[1, 2]], columns=["a", "a"]), ValueError),
        (pd.DataFrame({1: [1]}), TypeError),
        (None, TypeError),
    ],
)
def test_invalid_hash_tables(frame, exception):
    with pytest.raises(exception):
        frame_hash(frame)


@pytest.mark.parametrize("name", SNAPSHOT_TABLE_NAMES)
def test_each_table_affects_snapshot_hash(
    frozen_observations,
    frozen_index,
    name,
):
    tables = {
        key: getattr(frozen_observations, key)
        for key in SNAPSHOT_TABLE_NAMES
    }

    changed = tables[name].copy(deep=True)
    changed["snapshot_test_column"] = 1
    tables[name] = changed

    revised = IndexedObservations(**tables)

    assert compute_snapshot_hash(
        revised, frozen_index
    ) != compute_snapshot_hash(
        frozen_observations, frozen_index
    )


@pytest.mark.parametrize("name", SNAPSHOT_TABLE_NAMES)
def test_each_table_order_invariance(
    frozen_observations,
    frozen_index,
    name,
):
    tables = {
        key: getattr(frozen_observations, key)
        for key in SNAPSHOT_TABLE_NAMES
    }

    tables[name] = (
        tables[name]
        .iloc[::-1, ::-1]
        .reset_index(drop=True)
    )

    revised = IndexedObservations(**tables)

    assert compute_snapshot_hash(
        revised, frozen_index
    ) == compute_snapshot_hash(
        frozen_observations, frozen_index
    )


def test_revised_observation_same_round(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    tables = {
        key: getattr(frozen_observations, key)
        for key in SNAPSHOT_TABLE_NAMES
    }

    changed = tables["pace_contrast"].copy(deep=True)
    position = np.flatnonzero(
        changed["year"].to_numpy() == 2026
    )[0]

    col = changed.columns.get_loc("y")
    changed.iloc[position, col] += 0.001
    tables["pace_contrast"] = changed

    revised = IndexedObservations(**tables)

    old = build_live_snapshot(
        frozen_observations,
        frozen_index,
        snapshot_races,
        cfg=frozen_config,
    )

    new = build_live_snapshot(
        revised,
        frozen_index,
        snapshot_races,
        cfg=frozen_config,
    )

    assert new.latest_round == old.latest_round
    assert new.completed_races == old.completed_races
    assert new.race_ids == old.race_ids
    assert new.snapshot_hash != old.snapshot_hash
    assert new.snapshot_tag != old.snapshot_tag


@pytest.mark.parametrize("name", MODERN_TABLE_NAMES)
def test_inconsistent_race_coverage(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
    name,
):
    tables = {
        key: getattr(frozen_observations, key)
        for key in SNAPSHOT_TABLE_NAMES
    }

    table = tables[name]
    tables[name] = table.loc[
        table["raceId"] != EXPECTED_RACE_IDS[-1]
    ].copy()

    revised = IndexedObservations(**tables)

    with pytest.raises(ValueError, match="coverage"):
        build_live_snapshot(
            revised,
            frozen_index,
            snapshot_races,
            cfg=frozen_config,
        )


def test_missing_modelled_race_metadata(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    revised = snapshot_races.loc[
        snapshot_races["raceId"] != EXPECTED_RACE_IDS[-1]
    ]

    with pytest.raises(ValueError, match="missing"):
        build_live_snapshot(
            frozen_observations,
            frozen_index,
            revised,
            cfg=frozen_config,
        )


def test_duplicate_race_metadata(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    revised = pd.concat(
        [snapshot_races, snapshot_races.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate"):
        build_live_snapshot(
            frozen_observations,
            frozen_index,
            revised,
            cfg=frozen_config,
        )


@pytest.mark.parametrize(
    "column,value",
    [
        ("year", 2025),
        ("round", 0),
        ("round", np.nan),
        ("round", 21.5),
        ("round", 20),
    ],
)
def test_invalid_modelled_race_metadata(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
    column,
    value,
):
    revised = snapshot_races.copy(deep=True)

    if isinstance(value, float):
        revised[column] = revised[column].astype(float)

    revised.loc[
        revised["raceId"] == EXPECTED_RACE_IDS[-1],
        column,
    ] = value

    with pytest.raises(ValueError):
        build_live_snapshot(
            frozen_observations,
            frozen_index,
            revised,
            cfg=frozen_config,
        )


def test_unmodelled_future_calendar_race_ignored(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    extra = pd.DataFrame({
        "raceId": [int(snapshot_races["raceId"].max()) + 100],
        "year": [2026],
        "round": [99],
    })

    revised = pd.concat(
        [snapshot_races, extra],
        ignore_index=True,
    )

    original = build_live_snapshot(
        frozen_observations,
        frozen_index,
        snapshot_races,
        cfg=frozen_config,
    )

    updated = build_live_snapshot(
        frozen_observations,
        frozen_index,
        revised,
        cfg=frozen_config,
    )

    assert updated == original


def test_round_gap_supported(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    revised = snapshot_races.copy(deep=True)

    revised.loc[
        revised["raceId"] == EXPECTED_RACE_IDS[-1],
        "round",
    ] = 22

    snapshot = build_live_snapshot(
        frozen_observations,
        frozen_index,
        revised,
        cfg=frozen_config,
    )

    assert snapshot.completed_races == 21
    assert snapshot.latest_round == 22
    assert snapshot.snapshot_hash == EXPECTED_HASH
    assert snapshot.snapshot_tag == (
        f"through_r22_21gp_{EXPECTED_HASH}"
    )


def test_snapshot_rejects_historical_configuration(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    with pytest.raises(ValueError, match="live season"):
        build_live_snapshot(
            frozen_observations,
            frozen_index,
            snapshot_races,
            cfg=replace(frozen_config, ceiling_year=2025),
        )


def test_snapshot_repeatability_and_input_integrity(
    frozen_observations,
    frozen_index,
    frozen_config,
    snapshot_races,
):
    tables_before = {
        name: getattr(frozen_observations, name).copy(deep=True)
        for name in SNAPSHOT_TABLE_NAMES
    }

    index_before = deepcopy(frozen_index)
    races_before = snapshot_races.copy(deep=True)

    snapshots = [
        build_live_snapshot(
            frozen_observations,
            frozen_index,
            snapshot_races,
            cfg=frozen_config,
        )
        for _ in range(3)
    ]

    assert snapshots[0] == snapshots[1] == snapshots[2]

    for name, expected in tables_before.items():
        pd.testing.assert_frame_equal(
            getattr(frozen_observations, name),
            expected,
            check_exact=True,
        )

    pd.testing.assert_frame_equal(
        snapshot_races,
        races_before,
        check_exact=True,
    )

    for name in (
        "active_driver_years",
        "active_constructor_years",
        "unique_drivers",
        "dy_map",
        "d_map",
        "csy_map",
    ):
        assert getattr(frozen_index, name) == getattr(index_before, name)

    np.testing.assert_array_equal(
        frozen_index.dy_to_driver,
        index_before.dy_to_driver,
    )
