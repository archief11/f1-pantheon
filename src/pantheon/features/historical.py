"""Historical ordinal ranking features for the pre-modern model period."""

import pandas as pd

from pantheon.config import Config
from pantheon.data.ergast import RawTables
from pantheon.features.familiarity import attach_centered_familiarity


HISTORICAL_QUALIFYING_MIN_FIELD = 10

HISTORICAL_RACE_MIN_FIELD = 8

HISTORICAL_RACE_STATUS_PATTERN = (
    r"finished|\+\d+\s+laps?"
)

HISTORICAL_COMMON_COLUMNS = (
    "raceId",
    "year",
    "round",
    "driverId",
    "driver",
    "constructorId",
)

HISTORICAL_QUALIFYING_COLUMNS = (
    *HISTORICAL_COMMON_COLUMNS,
    "grid",
    "rank_value",
)

HISTORICAL_RACE_COLUMNS = (
    *HISTORICAL_COMMON_COLUMNS,
    "positionOrder",
    "status_str",
    "rank_value",
)


def prepare_historical_results(
    raw: RawTables,
    cfg: Config,
) -> pd.DataFrame:
    """
    Prepare the shared historical result population.

    Historical observations are restricted to the configured
    historical year interval. Grid and finishing positions are
    converted to numeric values, while driver and status metadata
    are resolved using the canonical raw-data lookup dictionaries.

    The original production preprocessing is preserved.
    Neither the raw tables nor their lookup dictionaries are
    modified.
    """

    results = raw.results.merge(
        raw.races[
            [
                "raceId",
                "year",
                "round",
            ]
        ],
        on="raceId",
        how="left",
        validate="many_to_one",
    ).copy()

    results = results[
        (
            results["year"]
            >= cfg.historical_floor_year
        )
        & (
            results["year"]
            <= cfg.historical_ceiling_year
        )
    ].copy()

    results["grid"] = pd.to_numeric(
        results["grid"],
        errors="coerce",
    )

    results["positionOrder"] = pd.to_numeric(
        results["positionOrder"],
        errors="coerce",
    )

    results["status_str"] = (
        results["statusId"]
        .map(raw.status_map)
        .fillna("")
        .astype(str)
        .str.lower()
    )

    results["driver"] = results[
        "driverId"
    ].map(raw.driver_ref)

    return results


def build_base_historical_qualifying(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct historical qualifying rankings before familiarity.

    Starting-grid order is used as the ordinal qualifying proxy.

    Only positive, non-missing grid positions are retained.
    Drivers are sorted by race and grid position before duplicate
    driver/GP observations are removed.

    A race must contain at least ten unique eligible drivers.

    Original grid values are preserved as rank_value. Ties and
    gaps are not resolved or renumbered.

    The prepared historical results are not modified.
    """

    hist_q = results[
        results["grid"].notna()
        & (results["grid"] > 0)
    ][
        list(HISTORICAL_COMMON_COLUMNS)
        + ["grid"]
    ].copy()

    hist_q = hist_q.sort_values(
        [
            "raceId",
            "grid",
        ]
    ).drop_duplicates(
        [
            "raceId",
            "driverId",
        ]
    )

    q_field_size = hist_q.groupby(
        "raceId"
    )["driverId"].transform("nunique")

    hist_q = hist_q[
        q_field_size >= HISTORICAL_QUALIFYING_MIN_FIELD
    ].copy()

    hist_q["rank_value"] = hist_q["grid"]

    return hist_q.reset_index(drop=True)


def build_base_historical_race(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct historical race rankings before familiarity.

    Only drivers whose status is Finished or an explicit
    lapped-finisher status are eligible.

    Retirement order is deliberately excluded because it is
    a poor proxy for latent race pace.

    Positive, non-missing finishing positions are retained.
    Drivers are sorted by race and finishing position before
    duplicate driver/GP observations are removed.

    A race must contain at least eight unique eligible drivers.

    Original finishing positions are preserved as rank_value.
    Ranking gaps are not removed or renumbered.

    The prepared historical results are not modified.
    """

    classified = results["status_str"].str.fullmatch(
        HISTORICAL_RACE_STATUS_PATTERN,
        na=False,
    )

    hist_race = results[
        classified
        & results["positionOrder"].notna()
        & (results["positionOrder"] > 0)
    ][
        list(HISTORICAL_COMMON_COLUMNS)
        + [
            "positionOrder",
            "status_str",
        ]
    ].copy()

    hist_race = hist_race.sort_values(
        [
            "raceId",
            "positionOrder",
        ]
    ).drop_duplicates(
        [
            "raceId",
            "driverId",
        ]
    )

    race_field_size = hist_race.groupby(
        "raceId"
    )["driverId"].transform("nunique")

    hist_race = hist_race[
        race_field_size >= HISTORICAL_RACE_MIN_FIELD
    ].copy()

    hist_race["rank_value"] = hist_race[
        "positionOrder"
    ]

    return hist_race.reset_index(drop=True)


def build_historical_rankings(
    raw: RawTables,
    driver_event_cov: pd.DataFrame,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construct complete historical ordinal ranking features.

    Qualifying and race rankings are constructed from a shared
    historical result population.

    Canonical organisational familiarity is attached using
    raceId and driverId. Familiarity is centred independently
    within the eligible field of each race and observation family.

    Missing familiarity is treated as an error rather than
    silently imputed.

    Returns
    -------
    hist_quali : pd.DataFrame
        Historical starting-grid rankings with familiarity.

    hist_race : pd.DataFrame
        Historical classified-finisher rankings with familiarity.

    Neither the raw tables nor the canonical familiarity lookup
    are modified.

    Model-state indexing and ranking packing are deliberately
    excluded from this feature-engineering function.
    """

    results = prepare_historical_results(
        raw,
        cfg,
    )

    hist_quali = build_base_historical_qualifying(
        results
    )

    hist_race = build_base_historical_race(
        results
    )

    hist_quali = attach_centered_familiarity(
        hist_quali,
        driver_event_cov,
        ["raceId"],
        label="Historical qualifying",
    )

    hist_race = attach_centered_familiarity(
        hist_race,
        driver_event_cov,
        ["raceId"],
        label="Historical race",
    )

    return (
        hist_quali.reset_index(drop=True),
        hist_race.reset_index(drop=True),
    )
