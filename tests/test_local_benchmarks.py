"""Integrity tests for the local Round 21 numerical benchmarks."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK = (
    ROOT
    / "benchmarks"
    / "v2.2-live-r21"
    / "deterministic_inputs"
)

pytestmark = pytest.mark.skipif(
    not BENCHMARK.is_dir(),
    reason="Local Round 21 benchmarks are unavailable.",
)


@pytest.fixture(scope="module")
def manifest():
    with (BENCHMARK / "manifest.json").open(
        encoding="utf-8"
    ) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def checksums():
    return pd.read_csv(BENCHMARK / "checksums.csv")


def test_snapshot_identity(manifest):
    assert manifest["snapshot_hash"] == "eadad3c999d3"
    assert manifest["completed_grands_prix"] == 21
    assert manifest["familiarity_half_life"] == 20
    assert manifest["sampling_performed"] is False


def test_file_integrity(checksums):
    assert len(checksums) == 33
    assert checksums["file"].is_unique

    for row in checksums.itertuples(index=False):
        path = BENCHMARK / row.file

        assert path.is_file(), f"Missing: {row.file}"
        assert path.stat().st_size == row.bytes

        with path.open("rb") as f:
            digest = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        assert digest == row.sha256, (
            f"Checksum mismatch: {row.file}"
        )


@pytest.mark.parametrize(
    "name, expected_rows",
    [
        ("driver_event_cov", 27610),
        ("df_pace", 11381),
        ("df_quali", 21076),
        ("pace_contrast", 5258),
        ("pace_level", 5258),
        ("q_contrast", 9427),
        ("q1_level", 5159),
        ("hist_quali", 5726),
        ("hist_race", 2490),
    ],
)
def test_feature_table_dimensions(name, expected_rows):
    df = pd.read_pickle(
        BENCHMARK / "features" / f"{name}.pkl"
    )

    assert len(df) == expected_rows


@pytest.mark.parametrize(
    "name, expected_rows",
    [
        ("drivers", 259),
        ("driver_states", 1244),
        ("constructor_states", 555),
    ],
)
def test_state_index_dimensions(name, expected_rows):
    df = pd.read_csv(
        BENCHMARK / "index" / f"{name}.csv"
    )

    assert len(df) == expected_rows


@pytest.mark.parametrize(
    "name, shape, nnz",
    [
        ("L_driver", (1244, 985), 4946),
        ("P_driver", (1244, 1244), 36076),
        ("P_car", (555, 555), 7169),
    ],
)
def test_sparse_operators(name, shape, nnz):
    from scipy.sparse import load_npz

    matrix = load_npz(
        BENCHMARK / "operators" / f"{name}.npz"
    )

    assert matrix.shape == shape
    assert matrix.nnz == nnz
    assert np.isfinite(matrix.data).all()


@pytest.mark.parametrize(
    "name, n_races, max_field",
    [
        ("hist_q_pack", 224, 28),
        ("hist_race_pack", 205, 20),
    ],
)
def test_historical_ranking_packs(
    name, n_races, max_field
):
    with np.load(
        BENCHMARK / "rankings" / f"{name}.npz",
        allow_pickle=False,
    ) as pack:

        assert int(pack["n_races"]) == n_races
        assert int(pack["max_field"]) == max_field


def test_log_probability_reference():
    logp_dir = BENCHMARK / "log_probability"

    with (logp_dir / "manifest.json").open(
        encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    expected = pd.read_csv(
        logp_dir / "expected_log_probability.csv",
        float_precision="round_trip",
    )

    assert metadata["snapshot_hash"] == "eadad3c999d3"
    assert metadata["parameter_dimensions"] == 1809
    assert metadata["jacobian_included"] is True

    assert len(expected) == 5
    assert len(metadata["logp_components"]) == 19

    components = metadata["logp_components"]

    assert np.isfinite(
        expected[components].to_numpy()
    ).all()

    np.testing.assert_allclose(
        expected["total_logp"].to_numpy(),
        expected[components].sum(axis=1).to_numpy(),
        rtol=0,
        atol=1e-8,
    )

    for label in metadata["reference_points"]:

        with np.load(
            logp_dir / f"{label}.npz",
            allow_pickle=False,
        ) as point:

            assert set(point.files) == set(
                metadata["parameter_shapes"]
            )

            assert sum(
                point[name].size
                for name in point.files
            ) == 1809

            for name in point.files:
                assert np.isfinite(point[name]).all()

                assert list(point[name].shape) == (
                    metadata["parameter_shapes"][name]
                )

                assert str(point[name].dtype) == (
                    metadata["parameter_dtypes"][name]
                )