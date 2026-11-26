"""State indexing for the joint driver-constructor model.

State populations are determined exclusively from observations
that contribute to the statistical likelihood.

Numerical state indices are deterministic and zero-based.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pantheon.features.builder import FeatureTables


DriverYear = tuple[str, int]
ConstructorYear = tuple[int, int]


@dataclass(frozen=True, eq=False)
class StateIndex:
    """Deterministic driver and constructor state mappings.

    The container is shallowly immutable. Its lists, dictionaries
    and NumPy arrays should be treated as read-only by callers.
    """

    active_driver_years: list[DriverYear]
    dy_map: dict[DriverYear, int]

    unique_drivers: list[str]
    d_map: dict[str, int]

    dy_to_driver: np.ndarray

    active_constructor_years: list[ConstructorYear]
    csy_map: dict[ConstructorYear, int]

    @property
    def n_drivers(self) -> int:
        """Number of unique modelled drivers."""

        return len(self.unique_drivers)

    @property
    def n_driver_years(self) -> int:
        """Number of active driver-season states."""

        return len(self.active_driver_years)

    @property
    def n_constructor_years(self) -> int:
        """Number of active constructor-season states."""

        return len(self.active_constructor_years)

    @property
    def n_driver_transitions(self) -> int:
        """Number of transitions between active driver seasons."""

        return self.n_driver_years - self.n_drivers


def build_state_index(features: FeatureTables) -> StateIndex:
    """Construct the combined historical and modern state index.

    Modern states are collected from the four pairwise likelihood
    tables. Historical states are collected from the two ranking
    tables.

    State ordering reproduces the original production notebook.
    No feature tables are modified.
    """

    used_dy: set[DriverYear] = set()
    used_csy: set[ConstructorYear] = set()

    # ------------------------------------------------------
    # Modern likelihood states
    # ------------------------------------------------------

    for df in features.modern_observations.values():

        used_dy.update(
            (driver, int(year))
            for driver, year in zip(
                df["driver_a"],
                df["year"],
            )
        )

        used_dy.update(
            (driver, int(year))
            for driver, year in zip(
                df["driver_b"],
                df["year"],
            )
        )

        used_csy.update(
            (int(constructor), int(year))
            for constructor, year in zip(
                df["constructorId"],
                df["year"],
            )
        )

    # ------------------------------------------------------
    # Historical likelihood states
    # ------------------------------------------------------

    for df in features.historical_rankings.values():

        used_dy.update(
            (driver, int(year))
            for driver, year in zip(
                df["driver"],
                df["year"],
            )
        )

        used_csy.update(
            (int(constructor), int(year))
            for constructor, year in zip(
                df["constructorId"],
                df["year"],
            )
        )

    # ------------------------------------------------------
    # Driver-season states
    # ------------------------------------------------------

    active_driver_years = sorted(used_dy)

    dy_map = {
        key: i
        for i, key in enumerate(active_driver_years)
    }

    # ------------------------------------------------------
    # Unique driver states
    # ------------------------------------------------------

    unique_drivers = sorted(
        {driver for driver, _ in active_driver_years}
    )

    d_map = {
        driver: i
        for i, driver in enumerate(unique_drivers)
    }

    dy_to_driver = np.array(
        [
            d_map[driver]
            for driver, _ in active_driver_years
        ],
        dtype=np.int64,
    )

    # ------------------------------------------------------
    # Constructor-season states
    # ------------------------------------------------------

    active_constructor_years = sorted(used_csy)

    csy_map = {
        key: i
        for i, key in enumerate(active_constructor_years)
    }

    return StateIndex(
        active_driver_years=active_driver_years,
        dy_map=dy_map,
        unique_drivers=unique_drivers,
        d_map=d_map,
        dy_to_driver=dy_to_driver,
        active_constructor_years=active_constructor_years,
        csy_map=csy_map,
    )


@dataclass(frozen=True, eq=False)
class CenteringWeights:
    """Observation weights aligned with the active model states.

    The arrays contain unnormalised weights. Seasonal normalisation
    is performed when constructing the centring operators.
    """

    dy_weight: np.ndarray
    csy_weight: np.ndarray


def build_centering_weights(
    features: FeatureTables,
    idx: StateIndex,
) -> CenteringWeights:
    """Construct observation-weighted seasonal centring weights.

    The original production accumulation order is preserved:
    modern pace, modern qualifying, historical qualifying,
    and historical race observations.

    An observation contributes only when both its driver-season
    and constructor-season states are represented in the model.
    """

    modern_obs = pd.concat(
        [
            features.df_pace[
                [
                    "driver",
                    "constructorId",
                    "year",
                    "pace_weight",
                ]
            ].rename(columns={"pace_weight": "weight"}),
            features.df_quali[
                [
                    "driver",
                    "constructorId",
                    "year",
                    "quali_weight",
                ]
            ].rename(columns={"quali_weight": "weight"}),
        ],
        ignore_index=True,
    )

    hist_q_obs = features.hist_quali[
        [
            "driver",
            "constructorId",
            "year",
        ]
    ].copy()

    hist_q_obs["weight"] = 1.0

    hist_r_obs = features.hist_race[
        [
            "driver",
            "constructorId",
            "year",
        ]
    ].copy()

    hist_r_obs["weight"] = 1.0

    obs = pd.concat(
        [
            modern_obs,
            hist_q_obs,
            hist_r_obs,
        ],
        ignore_index=True,
    )

    dy_weight = np.zeros(
        idx.n_driver_years,
        dtype=float,
    )

    csy_weight = np.zeros(
        idx.n_constructor_years,
        dtype=float,
    )

    for row in obs.itertuples(index=False):

        dy_key = (
            row.driver,
            int(row.year),
        )

        csy_key = (
            int(row.constructorId),
            int(row.year),
        )

        if dy_key not in idx.dy_map or csy_key not in idx.csy_map:
            continue

        dy_weight[idx.dy_map[dy_key]] += float(row.weight)

        csy_weight[idx.csy_map[csy_key]] += float(row.weight)

    return CenteringWeights(
        dy_weight=dy_weight,
        csy_weight=csy_weight,
    )


@dataclass(frozen=True, eq=False)
class IndexedObservations:
    """Likelihood input tables with attached model state indices.

    All tables are independent copies of the corresponding
    feature tables.
    """

    pace_contrast: pd.DataFrame
    pace_level: pd.DataFrame
    q_contrast: pd.DataFrame
    q1_level: pd.DataFrame
    hist_quali: pd.DataFrame
    hist_race: pd.DataFrame

    @property
    def modern_observations(self) -> dict[str, pd.DataFrame]:
        """Modern indexed likelihood tables."""

        return {
            "pace_contrast": self.pace_contrast,
            "pace_level": self.pace_level,
            "q_contrast": self.q_contrast,
            "q1_level": self.q1_level,
        }

    @property
    def historical_rankings(self) -> dict[str, pd.DataFrame]:
        """Historical indexed ranking tables."""

        return {
            "hist_quali": self.hist_quali,
            "hist_race": self.hist_race,
        }

    def as_dict(self) -> dict[str, pd.DataFrame]:
        """Return all indexed likelihood tables."""

        return {
            **self.modern_observations,
            **self.historical_rankings,
        }

    @property
    def n_modern_observations(self) -> int:
        """Number of modern likelihood input rows."""

        return sum(
            len(df)
            for df in self.modern_observations.values()
        )

    @property
    def n_historical_rankings(self) -> int:
        """Number of historical competitor rows."""

        return sum(
            len(df)
            for df in self.historical_rankings.values()
        )

    @property
    def n_likelihood_input_rows(self) -> int:
        """Total modern and historical likelihood input rows."""

        return (
            self.n_modern_observations
            + self.n_historical_rankings
        )


def index_modern_observations(
    df: pd.DataFrame,
    idx: StateIndex,
) -> pd.DataFrame:
    """Attach driver and constructor indices to a paired table.

    Preserve the original observation order, DataFrame index,
    feature columns and numerical values.
    """

    index_columns = ("dy_a", "dy_b", "csy")

    existing = [
        column
        for column in index_columns
        if column in df.columns
    ]

    if existing:
        raise ValueError(
            f"Modern observations already contain model indices: "
            f"{existing}"
        )

    out = df.copy(deep=True)

    out["dy_a"] = np.asarray(
        [
            idx.dy_map[(driver, int(year))]
            for driver, year in zip(
                out["driver_a"],
                out["year"],
            )
        ],
        dtype=np.int64,
    )

    out["dy_b"] = np.asarray(
        [
            idx.dy_map[(driver, int(year))]
            for driver, year in zip(
                out["driver_b"],
                out["year"],
            )
        ],
        dtype=np.int64,
    )

    out["csy"] = np.asarray(
        [
            idx.csy_map[(int(constructor), int(year))]
            for constructor, year in zip(
                out["constructorId"],
                out["year"],
            )
        ],
        dtype=np.int64,
    )

    return out


def index_historical_observations(
    df: pd.DataFrame,
    idx: StateIndex,
) -> pd.DataFrame:
    """Attach driver and constructor indices to a ranking table."""

    index_columns = ("dy", "csy")

    existing = [
        column
        for column in index_columns
        if column in df.columns
    ]

    if existing:
        raise ValueError(
            f"Historical observations already contain model indices: "
            f"{existing}"
        )

    out = df.copy(deep=True)

    out["dy"] = np.asarray(
        [
            idx.dy_map[(driver, int(year))]
            for driver, year in zip(
                out["driver"],
                out["year"],
            )
        ],
        dtype=np.int64,
    )

    out["csy"] = np.asarray(
        [
            idx.csy_map[(int(constructor), int(year))]
            for constructor, year in zip(
                out["constructorId"],
                out["year"],
            )
        ],
        dtype=np.int64,
    )

    return out


def attach_model_indices(
    features: FeatureTables,
    idx: StateIndex,
) -> IndexedObservations:
    """Construct all six indexed likelihood input tables.

    No feature tables or state mappings are modified.
    """

    modern = {
        name: index_modern_observations(df, idx)
        for name, df in features.modern_observations.items()
    }

    historical = {
        name: index_historical_observations(df, idx)
        for name, df in features.historical_rankings.items()
    }

    return IndexedObservations(
        **modern,
        **historical,
    )
