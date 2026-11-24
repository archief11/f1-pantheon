
"""Model configuration and repository path management for F1 Pantheon."""

from dataclasses import dataclass, replace
from pathlib import Path


# ------------------------------------------------------------------
# Production coverage and familiarity specification
# ------------------------------------------------------------------

HISTORICAL_END_YEAR = 2025
LIVE_YEAR = 2026

LIVE_FAMILIARITY_SPEC = "memory_20gp"
LIVE_FAMILIARITY_HALF_LIFE_GP = 20


# ------------------------------------------------------------------
# Repository discovery
# ------------------------------------------------------------------

def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository containing the historical Ergast dataset."""

    current = (
        Path(start) if start is not None
        else Path(__file__).parent
    ).resolve()

    for directory in (current, *current.parents):
        if (directory / "data" / "ergast_data" / "races.csv").is_file():
            return directory

    raise FileNotFoundError(
        "Could not locate the F1 Pantheon repository "
        "and its Ergast dataset."
    )


# ------------------------------------------------------------------
# Repository paths
# ------------------------------------------------------------------

@dataclass(frozen=True)
class ProjectPaths:
    """Centralised filesystem paths for a Pantheon repository."""

    root: Path

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).resolve())

    @classmethod
    def discover(cls, start: Path | None = None) -> "ProjectPaths":
        return cls(root=find_project_root(start))

    @property
    def data_dir(self) -> Path:
        return self.root / "data" / "ergast_data"

    @property
    def cache_dir(self) -> Path:
        return self.root / "notebooks" / "jolpica_cache"

    @property
    def output_dir(self) -> Path:
        return self.root / "notebooks" / "model_outputs"

    @property
    def releases_dir(self) -> Path:
        return self.root / "releases"

    @property
    def benchmarks_dir(self) -> Path:
        return self.root / "benchmarks"

    @property
    def docs_dir(self) -> Path:
        return self.root / "docs"


# ------------------------------------------------------------------
# Statistical model configuration
# ------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """Immutable statistical model and observation configuration."""

    data_dir: str
    output_dir: str

    # Historical coverage.
    historical_floor_year: int = 1982
    historical_ceiling_year: int = 1995

    # Modern coverage.
    modern_floor_year: int = 1996
    ceiling_year: int = HISTORICAL_END_YEAR

    # Modern race-pace construction.
    min_clean_laps: int = 12
    min_drivers_per_lap: int = 8
    min_field_drivers: int = 10

    # Context correction.
    tenure_scale_races: float = 18.0
    gamma_tenure_sigma: float = 0.15

    # Driver state space.
    rho_driver: float = 0.85
    sigma_driver_base_prior: float = 0.75
    sigma_driver_drift_prior: float = 0.25

    # Constructor-season effect.
    sigma_car_prior: float = 0.75

    # Modern observation likelihoods.
    obs_sigma_prior: float = 0.75
    student_t_nu: int = 4

    # Historical Plackett-Luce temperatures.
    hist_quali_tau_median: float = 1.5
    hist_race_tau_median: float = 2.0
    hist_tau_log_sigma: float = 0.5


# ------------------------------------------------------------------
# Configuration factories
# ------------------------------------------------------------------

def historical_config(paths: ProjectPaths | None = None) -> Config:
    """Construct the completed-season 1982-2025 configuration."""

    paths = paths if paths is not None else ProjectPaths.discover()

    return Config(
        data_dir=str(paths.data_dir),
        output_dir=str(
            paths.output_dir / "joint_driver_car_v2_1_1982_2025"
        ),
        ceiling_year=HISTORICAL_END_YEAR,
    )


def live_config(
    paths: ProjectPaths | None = None,
    live_year: int = LIVE_YEAR,
) -> Config:
    """Extend the historical configuration to a live season."""

    paths = paths if paths is not None else ProjectPaths.discover()

    if live_year <= HISTORICAL_END_YEAR:
        raise ValueError(
            "The live year must follow the historical coverage endpoint."
        )

    return replace(
        historical_config(paths),
        ceiling_year=live_year,
        output_dir=str(
            paths.output_dir
            / f"joint_driver_car_v2_1_1982_{live_year}_LIVE"
        ),
    )
