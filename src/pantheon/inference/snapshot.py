"""Deterministic identity for live Pantheon model-input snapshots.

The digest preserves the legacy Stage 32H-B algorithm. It identifies
the six indexed likelihood tables and selected state/familiarity
metadata, rather than every aspect of the statistical configuration.

Sampling configuration and checkpoint compatibility are separate
responsibilities.
"""

from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np
import pandas as pd

from pantheon.config import (
    Config,
    HISTORICAL_END_YEAR,
    LIVE_FAMILIARITY_SPEC,
    LIVE_FAMILIARITY_HALF_LIFE_GP,
)
from pantheon.model.indexing import IndexedObservations, StateIndex


MODERN_TABLE_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)

SNAPSHOT_TABLE_NAMES = (
    *MODERN_TABLE_NAMES,
    "hist_quali",
    "hist_race",
)


@dataclass(frozen=True)
class LiveSnapshot:
    """Immutable identity of a modelled live-season snapshot."""

    year: int
    race_ids: tuple[int, ...]
    latest_round: int
    snapshot_hash: str

    def __post_init__(self) -> None:
        if type(self.year) is not int:
            raise TypeError("year must be an integer.")

        if self.year <= HISTORICAL_END_YEAR:
            raise ValueError("year must follow historical coverage.")

        if type(self.race_ids) is not tuple:
            raise TypeError("race_ids must be a tuple.")

        if not self.race_ids:
            raise ValueError("race_ids must not be empty.")

        if any(type(value) is not int for value in self.race_ids):
            raise TypeError("race_ids must contain integers.")

        if any(value <= 0 for value in self.race_ids):
            raise ValueError("race_ids must be positive.")

        if tuple(sorted(set(self.race_ids))) != self.race_ids:
            raise ValueError("race_ids must be sorted and unique.")

        if type(self.latest_round) is not int:
            raise TypeError("latest_round must be an integer.")

        if self.latest_round < len(self.race_ids):
            raise ValueError(
                "latest_round cannot precede the completed race count."
            )

        if type(self.snapshot_hash) is not str:
            raise TypeError("snapshot_hash must be a string.")

        if re.fullmatch(r"[0-9a-f]{12}", self.snapshot_hash) is None:
            raise ValueError(
                "snapshot_hash must contain 12 lowercase hexadecimal characters."
            )

    @property
    def completed_races(self) -> int:
        return len(self.race_ids)

    @property
    def snapshot_tag(self) -> str:
        return (
            f"through_r{self.latest_round:02d}_"
            f"{self.completed_races}gp_"
            f"{self.snapshot_hash}"
        )


def _update_dataframe_hash(hasher, label: str, df: pd.DataFrame) -> None:
    """Append a table using the original notebook hash representation."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{label} must be a pandas DataFrame.")

    if not df.columns.is_unique:
        raise ValueError(f"{label} contains duplicate columns.")

    if any(not isinstance(col, str) for col in df.columns):
        raise TypeError(f"{label} column names must be strings.")

    columns = sorted(df.columns.tolist())

    if not columns:
        raise ValueError(f"No hashable columns found for {label}.")

    hasher.update(label.encode("utf-8"))

    x = df[columns].copy().reset_index(drop=True)

    for col in x.columns:
        if x[col].dtype == object:
            x[col] = x[col].astype("string").fillna("<NA>")

    hasher.update(json.dumps(columns).encode("utf-8"))

    row_hash = np.sort(
        pd.util.hash_pandas_object(
            x,
            index=False,
        ).to_numpy(dtype=np.uint64)
    )

    hasher.update(row_hash.tobytes())


def compute_snapshot_hash(
    observations: IndexedObservations,
    index: StateIndex,
) -> str:
    """Compute the legacy-compatible model-input snapshot digest."""

    if not isinstance(observations, IndexedObservations):
        raise TypeError("observations must be IndexedObservations.")

    if not isinstance(index, StateIndex):
        raise TypeError("index must be a StateIndex.")

    hasher = hashlib.sha256()

    for name in SNAPSHOT_TABLE_NAMES:
        _update_dataframe_hash(
            hasher,
            name,
            getattr(observations, name),
        )

    hasher.update(
        (
            f"driver_states={len(index.active_driver_years)};"
            f"constructor_states={len(index.active_constructor_years)};"
            f"familiarity={LIVE_FAMILIARITY_SPEC};"
            f"half_life={LIVE_FAMILIARITY_HALF_LIFE_GP}"
        ).encode("utf-8")
    )

    return hasher.hexdigest()[:12]


def _integer_values(series: pd.Series, label: str) -> np.ndarray:
    """Validate integer-valued race metadata without silent truncation."""

    if series.isna().any():
        raise ValueError(f"{label} contains missing values.")

    if any(isinstance(value, (bool, np.bool_)) for value in series):
        raise TypeError(f"{label} must not contain Boolean values.")

    numeric = pd.to_numeric(series, errors="raise")
    values = numeric.to_numpy()

    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains non-finite values.")

    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{label} contains non-integral values.")

    if np.any(values <= 0) or np.any(values >= 2**63):
        raise ValueError(f"{label} contains out-of-range values.")

    return values.astype(np.int64)


def _derive_live_coverage(
    observations: IndexedObservations,
    races: pd.DataFrame,
    *,
    year: int,
) -> tuple[tuple[int, ...], int]:
    """Resolve coverage from modelled races, not the scheduled calendar."""

    modelled = None

    for name in MODERN_TABLE_NAMES:
        table = getattr(observations, name)

        if not {"year", "raceId"}.issubset(table.columns):
            raise ValueError(f"{name} is missing year or raceId.")

        if table.empty:
            raise ValueError(f"{name} must not be empty.")

        years = _integer_values(table["year"], f"{name}.year")
        ids = _integer_values(table["raceId"], f"{name}.raceId")

        if np.any(years > year):
            raise ValueError(f"{name} contains future observations.")

        current = set(int(value) for value in ids[years == year])

        if not current:
            raise ValueError(f"{name} has no live-season observations.")

        if modelled is None:
            modelled = current
        elif current != modelled:
            raise ValueError(f"{name} has inconsistent live race coverage.")

    if not isinstance(races, pd.DataFrame):
        raise TypeError("races must be a pandas DataFrame.")

    if not {"raceId", "year", "round"}.issubset(races.columns):
        raise ValueError("races is missing required metadata columns.")

    race_ids = _integer_values(races["raceId"], "races.raceId")

    if len(np.unique(race_ids)) != len(race_ids):
        raise ValueError("races contains duplicate race IDs.")

    selected = np.isin(race_ids, tuple(modelled))
    metadata = races.loc[selected]

    if len(metadata) != len(modelled):
        raise ValueError("Some modelled race IDs are missing from races.")

    years = _integer_values(metadata["year"], "modelled race year")
    rounds = _integer_values(metadata["round"], "modelled race round")

    if not np.all(years == year):
        raise ValueError("Modelled races resolve to the wrong season.")

    if len(np.unique(rounds)) != len(rounds):
        raise ValueError("Modelled races resolve to duplicate rounds.")

    return tuple(sorted(modelled)), int(rounds.max())


def build_live_snapshot(
    observations: IndexedObservations,
    index: StateIndex,
    races: pd.DataFrame,
    *,
    cfg: Config,
) -> LiveSnapshot:
    """Build a live snapshot without modifying inputs or performing I/O.

    The caller supplies validated, indexed model observations. Full
    statistical input validation belongs to the model builder.
    """

    if not isinstance(observations, IndexedObservations):
        raise TypeError("observations must be IndexedObservations.")

    if not isinstance(index, StateIndex):
        raise TypeError("index must be a StateIndex.")

    if not isinstance(cfg, Config):
        raise TypeError("cfg must be a Config.")

    year = cfg.ceiling_year

    if type(year) is not int or year <= HISTORICAL_END_YEAR:
        raise ValueError("cfg must describe a live season.")

    race_ids, latest_round = _derive_live_coverage(
        observations,
        races,
        year=year,
    )

    return LiveSnapshot(
        year=year,
        race_ids=race_ids,
        latest_round=latest_round,
        snapshot_hash=compute_snapshot_hash(observations, index),
    )
