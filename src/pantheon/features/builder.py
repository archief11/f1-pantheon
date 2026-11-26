"""Consolidated feature construction for the Pantheon model.

The feature layer converts validated raw Formula 1 data into the
unindexed observation tables required by the joint driver-car model.

Model indexing, likelihood construction, inference and release
generation belong to subsequent layers.
"""

from dataclasses import dataclass

import pandas as pd

from pantheon.config import Config
from pantheon.data.ergast import RawTables

from pantheon.features.familiarity import (
    FamiliarityModel,
    FamiliarityLookup,
    build_familiarity_model,
    attach_centered_familiarity,
)

from pantheon.features.pace import (
    build_base_pace,
)

from pantheon.features.qualifying import (
    build_base_qualifying,
)

from pantheon.features.observations import (
    build_modern_observations,
)

from pantheon.features.historical import (
    build_historical_rankings,
)


# ==========================================================
# Feature table names
# ==========================================================


FEATURE_TABLE_NAMES = (
    "driver_event_cov",
    "df_pace",
    "df_quali",
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
    "hist_quali",
    "hist_race",
)


MODERN_OBSERVATION_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)


HISTORICAL_RANKING_NAMES = (
    "hist_quali",
    "hist_race",
)


# ==========================================================
# Feature output contracts
# ==========================================================


@dataclass(frozen=True, eq=False)
class FeatureTables:
    """Complete unindexed feature tables for the joint model.

    The field names and ordering preserve the established Pantheon
    production feature contract.

    Freezing this dataclass prevents field reassignment but does not
    make its underlying pandas DataFrames immutable.

    Dictionary accessors return new dictionaries containing references
    to the existing DataFrames, rather than copies of those DataFrames.
    """

    driver_event_cov: pd.DataFrame

    df_pace: pd.DataFrame
    df_quali: pd.DataFrame

    pace_contrast: pd.DataFrame
    pace_level: pd.DataFrame

    q_contrast: pd.DataFrame
    q1_level: pd.DataFrame

    hist_quali: pd.DataFrame
    hist_race: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        """Return all nine feature tables in production order."""

        return {
            name: getattr(self, name)
            for name in FEATURE_TABLE_NAMES
        }

    @property
    def modern_observations(self) -> dict[str, pd.DataFrame]:
        """Return the four modern likelihood observation tables."""

        return {
            name: getattr(self, name)
            for name in MODERN_OBSERVATION_NAMES
        }

    @property
    def historical_rankings(self) -> dict[str, pd.DataFrame]:
        """Return the two historical ordinal ranking tables."""

        return {
            name: getattr(self, name)
            for name in HISTORICAL_RANKING_NAMES
        }

    @property
    def n_modern_observations(self) -> int:
        """Return the total number of modern observation rows."""

        return sum(
            len(table)
            for table in self.modern_observations.values()
        )

    @property
    def n_historical_rankings(self) -> int:
        """Return the total number of historical ranking rows."""

        return sum(
            len(table)
            for table in self.historical_rankings.values()
        )

    @property
    def n_likelihood_input_rows(self) -> int:
        """Return the combined modern and historical input row count.

        This counts input rows, not independent likelihood terms.
        Historical rankings are subsequently packed by race.
        """

        return (
            self.n_modern_observations
            + self.n_historical_rankings
        )

    @property
    def n_feature_rows(self) -> int:
        """Return the aggregate row count across all feature tables."""

        return sum(
            len(table)
            for table in self.as_dict().values()
        )

    @property
    def n_feature_cells(self) -> int:
        """Return the aggregate cell count across all feature tables."""

        return sum(
            int(table.size)
            for table in self.as_dict().values()
        )


@dataclass(frozen=True, eq=False)
class FeatureBuildDiagnostics:
    """Intermediate feature construction objects for provenance audits.

    These objects support debugging and numerical regression tests.
    They are not additional model inputs.

    As with FeatureTables, freezing the dataclass does not recursively
    freeze its underlying DataFrames or familiarity objects.
    """

    base_pace: pd.DataFrame
    base_quali: pd.DataFrame

    familiarity: FamiliarityModel
    lookup: FamiliarityLookup


# ==========================================================
# Production feature construction
# ==========================================================


def build_features_with_diagnostics(
    raw: RawTables,
    cfg: Config,
) -> tuple[FeatureTables, FeatureBuildDiagnostics]:
    """Construct the complete feature layer and diagnostic objects.

    Parameters
    ----------
    raw
        Validated raw Formula 1 tables, including any required
        historical augmentation, corrections and live-season data.

    cfg
        Model configuration defining the historical and modern
        observation periods and feature construction thresholds.

    Returns
    -------
    features
        The nine unindexed production feature tables.

    diagnostics
        Intermediate base observations, organisational familiarity
        model and canonical familiarity lookup.

    Notes
    -----
    This function preserves the validated Pantheon production
    construction sequence. It performs no data ingestion, network
    requests, filesystem writes, model indexing or inference.

    The organisational familiarity specification is defined by
    the locked familiarity module.

    Input validation and numerical transformations are delegated
    to the individual feature modules.
    """

    # ------------------------------------------------------
    # 1. Construct base modern observations
    # ------------------------------------------------------

    base_pace = build_base_pace(
        raw,
        cfg,
    )

    base_quali = build_base_qualifying(
        raw,
        cfg,
    )

    # ------------------------------------------------------
    # 2. Construct organisational familiarity
    # ------------------------------------------------------

    familiarity = build_familiarity_model(
        raw
    )

    # ------------------------------------------------------
    # 3. Prepare observation-specific familiarity
    # ------------------------------------------------------

    pace_obs = familiarity.prepare(
        base_pace,
        label="Race pace",
    )

    quali_obs = familiarity.prepare(
        base_quali,
        label="Timed qualifying",
    )

    # ------------------------------------------------------
    # 4. Resolve the canonical familiarity lookup
    # ------------------------------------------------------

    lookup = familiarity.build_lookup(
        pace_obs,
        quali_obs,
    )

    cov = lookup.driver_event_cov

    # ------------------------------------------------------
    # 5. Attach population-centred familiarity
    # ------------------------------------------------------

    df_pace = attach_centered_familiarity(
        base_pace,
        cov,
        ["raceId"],
        label="Race pace",
    )

    df_quali = attach_centered_familiarity(
        base_quali,
        cov,
        ["raceId", "session"],
        label="Timed qualifying",
    )

    # ------------------------------------------------------
    # 6. Construct modern likelihood observations
    # ------------------------------------------------------

    modern = build_modern_observations(
        df_pace,
        df_quali,
    )

    # ------------------------------------------------------
    # 7. Construct historical ordinal rankings
    # ------------------------------------------------------

    hist_quali, hist_race = (
        build_historical_rankings(
            raw,
            cov,
            cfg,
        )
    )

    # ------------------------------------------------------
    # 8. Assemble the production feature tables
    # ------------------------------------------------------

    features = FeatureTables(
        driver_event_cov=cov,
        df_pace=df_pace,
        df_quali=df_quali,
        pace_contrast=modern["pace_contrast"],
        pace_level=modern["pace_level"],
        q_contrast=modern["q_contrast"],
        q1_level=modern["q1_level"],
        hist_quali=hist_quali,
        hist_race=hist_race,
    )

    # ------------------------------------------------------
    # 9. Assemble intermediate diagnostic objects
    # ------------------------------------------------------

    diagnostics = FeatureBuildDiagnostics(
        base_pace=base_pace,
        base_quali=base_quali,
        familiarity=familiarity,
        lookup=lookup,
    )

    return features, diagnostics


def build_features(
    raw: RawTables,
    cfg: Config,
) -> FeatureTables:
    """Construct the complete unindexed production feature layer.

    This is the standard production entry point.

    Use build_features_with_diagnostics when intermediate
    observations and familiarity provenance are required.
    """

    features, _ = build_features_with_diagnostics(
        raw,
        cfg,
    )

    return features
