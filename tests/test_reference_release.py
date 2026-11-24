
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest


# Frozen Round 21 reference configuration

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "releases" / "v2.2-live-r21"

SNAPSHOT_HASH = "eadad3c999d3"
SNAPSHOT_TAG = "through_r21_21gp_eadad3c999d3"

N_DRIVERS = 98
N_DRAWS = 4000
N_CHAINS = 4

COMPLETED_GPS = 21
SCHEDULED_GPS = 23
SEASON_FRACTION = COMPLETED_GPS / SCHEDULED_GPS

PEAK_WEIGHT = 0.60
LONGEVITY_WEIGHT = 0.40

ATOL = 1e-10

PREFIX = (
    "pantheon_jaws_1982_2026_LIVE_v2_2_"
    f"{SNAPSHOT_TAG}_21of23gp"
)


# Reference fixtures

@pytest.fixture(scope="module")
def board():
    return pd.read_csv(REFERENCE / f"{PREFIX}.csv")


@pytest.fixture(scope="module")
def draws():
    path = REFERENCE / f"{PREFIX}_draws.npz"

    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


@pytest.fixture(scope="module")
def manifest():
    path = REFERENCE / f"{PREFIX}_manifest.json"

    with path.open(encoding="utf-8") as file:
        return json.load(file)


# Release metadata

def test_snapshot_identity(manifest):
    assert manifest["snapshot_hash"] == SNAPSHOT_HASH
    assert manifest["snapshot_tag"] == SNAPSHOT_TAG
    assert manifest["product_version"] == "v2_2"


def test_season_exposure(manifest, draws, board):
    live = manifest["live_2026"]

    assert live["completed_grands_prix"] == COMPLETED_GPS
    assert live["scheduled_grands_prix"] == SCHEDULED_GPS
    assert live["latest_completed_round"] == 21

    assert live["season_fraction"] == pytest.approx(SEASON_FRACTION)

    assert draws["completed_2026_gps"].item() == COMPLETED_GPS
    assert draws["scheduled_2026_gps"].item() == SCHEDULED_GPS

    np.testing.assert_allclose(
        draws["season_fraction_2026"],
        SEASON_FRACTION,
        rtol=0,
        atol=ATOL,
    )

    np.testing.assert_allclose(
        board["season_weight_2026"],
        SEASON_FRACTION,
        rtol=0,
        atol=ATOL,
    )


def test_model_configuration(manifest):
    model = manifest["model"]

    assert model["familiarity_half_life_missed_gp"] == 20
    assert model["posterior_draws"] == N_DRAWS
    assert model["chains"] == N_CHAINS


def test_scoring_configuration(manifest):
    jaws = manifest["jaws"]

    assert jaws["peak_weight"] == PEAK_WEIGHT
    assert jaws["longevity_weight"] == LONGEVITY_WEIGHT

    assert jaws["live_2026_season_weight"] == pytest.approx(
        SEASON_FRACTION
    )


# Leaderboard integrity

def test_leaderboard_dimensions(board):
    assert board.shape == (N_DRIVERS, 27)
    assert board["driver"].is_unique
    assert board["driver"].notna().all()
    assert (board["policy"] == "PRORATA_2026").all()


def test_eligibility(board, manifest):
    eligibility = manifest["eligibility"]

    assert eligibility["normalisation_pool_size"] == 99
    assert eligibility["eligible_driver_count"] == N_DRIVERS

    assert eligibility["minimum_actual_starts"] == 35
    assert eligibility["minimum_unique_actual_start_teammates"] == 3
    assert eligibility["minimum_equivalent_modelled_seasons"] == 5.0

    assert (board["starts"] >= 35).all()
    assert (board["unique_teammates"] >= 3).all()
    assert (board["equivalent_seasons"] >= 5.0 - ATOL).all()


def test_point_rank_order(board):
    ordered = board.sort_values("point_rank")

    np.testing.assert_array_equal(
        ordered["point_rank"].to_numpy(),
        np.arange(1, N_DRIVERS + 1),
    )

    scores = ordered["jaws_mean"].to_numpy()

    assert np.all(np.diff(scores) <= ATOL)


# Posterior archive integrity

def test_driver_alignment(board, draws):
    drivers = draws["drivers"]

    assert drivers.shape == (N_DRIVERS,)
    assert len(np.unique(drivers)) == N_DRIVERS
    assert set(drivers) == set(board["driver"])


@pytest.mark.parametrize(
    "key",
    [
        "jaws",
        "rank",
        "peak_score",
        "longevity_score",
        "peak_raw",
        "career_surplus",
    ],
)
def test_posterior_array_integrity(draws, key):
    values = draws[key]

    assert values.shape == (N_DRAWS, N_DRIVERS)
    assert np.isfinite(values).all()


def test_career_surplus_nonnegative(draws):
    assert np.all(draws["career_surplus"] >= -ATOL)


# Numerical scoring consistency

def test_jaws_reconstruction(draws):
    reconstructed = (
        PEAK_WEIGHT * draws["peak_score"]
        + LONGEVITY_WEIGHT * draws["longevity_score"]
    )

    np.testing.assert_allclose(
        draws["jaws"],
        reconstructed,
        rtol=0,
        atol=ATOL,
    )


@pytest.mark.parametrize(
    "archive_key, board_column",
    [
        ("jaws", "jaws_mean"),
        ("rank", "rank_mean"),
        ("peak_score", "peak_score_mean"),
        ("longevity_score", "longevity_score_mean"),
        ("peak_raw", "peak_raw_mean"),
        ("career_surplus", "surplus_raw_mean"),
    ],
)
def test_posterior_means(board, draws, archive_key, board_column):
    aligned = board.set_index("driver").loc[draws["drivers"]]

    expected = aligned[board_column].to_numpy()
    actual = draws[archive_key].mean(axis=0)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=ATOL,
    )


def test_posterior_rank_permutations(draws):
    ranks = draws["rank"]

    assert np.issubdtype(ranks.dtype, np.integer)

    expected = np.broadcast_to(
        np.arange(1, N_DRIVERS + 1),
        ranks.shape,
    )

    np.testing.assert_array_equal(
        np.sort(ranks, axis=1),
        expected,
    )


def test_posterior_rank_order(draws):
    order = np.argsort(draws["rank"], axis=1)

    ordered_scores = np.take_along_axis(
        draws["jaws"],
        order,
        axis=1,
    )

    assert np.all(np.diff(ordered_scores, axis=1) <= ATOL)


# Recorded statistical validation

def test_posterior_health_manifest(manifest):
    validation = manifest["validation"]

    assert validation["stage_32h_c_health_gate"] == "PASS"
    assert validation["divergences"] == 0
    assert validation["max_rhat"] <= 1.01
    assert validation["min_bulk_ess"] >= 400
    assert validation["min_tail_ess"] >= 400
    assert validation["min_bfmi"] >= 0.30


def test_historical_validation_status(manifest):
    stability = manifest["validation"][
        "stage_32h_e_historical_score_stability"
    ]

    assert stability["status"] == "NOT_EVALUATED"
    assert stability["jaws_pearson"] is None
    assert stability["jaws_spearman"] is None
