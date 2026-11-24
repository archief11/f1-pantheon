
"""Regression tests for Pantheon configuration and path management."""

import json
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

import pytest

from pantheon.config import (
    Config,
    ProjectPaths,
    find_project_root,
    historical_config,
    live_config,
    HISTORICAL_END_YEAR,
    LIVE_YEAR,
    LIVE_FAMILIARITY_SPEC,
    LIVE_FAMILIARITY_HALF_LIFE_GP,
)


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_MANIFEST = (
    ROOT
    / "benchmarks"
    / "v2.2-live-r21"
    / "deterministic_inputs"
    / "manifest.json"
)


# ------------------------------------------------------------------
# Repository discovery and paths
# ------------------------------------------------------------------

def test_project_root_discovery():
    assert find_project_root() == ROOT


def test_project_root_discovery_from_nested_directory():
    assert find_project_root(ROOT / "src" / "pantheon") == ROOT


def test_project_root_discovery_independent_of_cwd(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    assert find_project_root() == ROOT


def test_project_root_discovery_failure(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_project_root(tmp_path)


def test_project_paths():
    paths = ProjectPaths.discover()

    assert paths.root == ROOT
    assert paths.data_dir == ROOT / "data" / "ergast_data"
    assert paths.cache_dir == ROOT / "notebooks" / "jolpica_cache"
    assert paths.output_dir == ROOT / "notebooks" / "model_outputs"
    assert paths.releases_dir == ROOT / "releases"
    assert paths.benchmarks_dir == ROOT / "benchmarks"
    assert paths.docs_dir == ROOT / "docs"

    assert (paths.data_dir / "races.csv").is_file()


def test_configuration_does_not_create_directories(tmp_path):
    paths = ProjectPaths(root=tmp_path)

    historical_config(paths)
    live_config(paths)

    assert not paths.output_dir.exists()
    assert not paths.cache_dir.exists()


# ------------------------------------------------------------------
# Historical and live configurations
# ------------------------------------------------------------------

def test_historical_configuration():
    cfg = historical_config()

    assert isinstance(cfg, Config)
    assert cfg.historical_floor_year == 1982
    assert cfg.historical_ceiling_year == 1995
    assert cfg.modern_floor_year == 1996
    assert cfg.ceiling_year == 2025
    assert HISTORICAL_END_YEAR == 2025


def test_live_configuration():
    cfg = live_config()

    assert isinstance(cfg, Config)
    assert cfg.ceiling_year == 2026
    assert LIVE_YEAR == 2026


def test_historical_live_configuration_differences():
    historical = asdict(historical_config())
    live = asdict(live_config())

    differences = {
        key
        for key in historical
        if historical[key] != live[key]
    }

    assert differences == {"ceiling_year", "output_dir"}


def test_configuration_paths_are_absolute():
    for cfg in (historical_config(), live_config()):
        assert Path(cfg.data_dir).is_absolute()
        assert Path(cfg.output_dir).is_absolute()


def test_configuration_is_immutable():
    cfg = live_config()

    with pytest.raises(FrozenInstanceError):
        cfg.rho_driver = 0.5


def test_future_live_year():
    cfg = live_config(live_year=2027)

    assert cfg.ceiling_year == 2027
    assert Path(cfg.output_dir).name == (
        "joint_driver_car_v2_1_1982_2027_LIVE"
    )


@pytest.mark.parametrize("year", [2024, 2025])
def test_invalid_live_year(year):
    with pytest.raises(ValueError):
        live_config(live_year=year)


# ------------------------------------------------------------------
# Statistical configuration
# ------------------------------------------------------------------

def test_statistical_defaults():
    cfg = live_config()

    expected = {
        "min_clean_laps": 12,
        "min_drivers_per_lap": 8,
        "min_field_drivers": 10,
        "tenure_scale_races": 18.0,
        "gamma_tenure_sigma": 0.15,
        "rho_driver": 0.85,
        "sigma_driver_base_prior": 0.75,
        "sigma_driver_drift_prior": 0.25,
        "sigma_car_prior": 0.75,
        "obs_sigma_prior": 0.75,
        "student_t_nu": 4,
        "hist_quali_tau_median": 1.5,
        "hist_race_tau_median": 2.0,
        "hist_tau_log_sigma": 0.5,
    }

    for key, value in expected.items():
        assert getattr(cfg, key) == value, key


def test_production_familiarity_specification():
    assert LIVE_FAMILIARITY_SPEC == "memory_20gp"
    assert LIVE_FAMILIARITY_HALF_LIFE_GP == 20


# ------------------------------------------------------------------
# Frozen Round 21 numerical reference
# ------------------------------------------------------------------

@pytest.mark.skipif(
    not BENCHMARK_MANIFEST.is_file(),
    reason="Local Round 21 deterministic benchmark unavailable",
)
def test_configuration_matches_round21_benchmark():
    with BENCHMARK_MANIFEST.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    expected = manifest["configuration"].copy()
    actual = asdict(live_config())

    # Filesystem locations deliberately differ because the
    # benchmark reconstruction used isolated output directories.
    for key in ("data_dir", "output_dir"):
        expected.pop(key)
        actual.pop(key)

    # Compare every remaining configuration field.
    assert actual == expected

    assert (
        LIVE_FAMILIARITY_HALF_LIFE_GP
        == manifest["familiarity_half_life"]
    )
