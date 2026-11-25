import numpy as np
import pandas as pd

from pantheon.config import Config
from pantheon.data.ergast import RawTables
from pantheon.features.familiarity import attach_centered_familiarity
from pantheon.features.utils import robust_scale


PACE_COLUMNS = (
    "raceId",
    "year",
    "driverId",
    "driver",
    "constructorId",
    "y_pace",
    "pace_weight",
    "n_comparable_laps",
)


def build_base_pace(
    raw: RawTables,
    cfg: Config,
) -> pd.DataFrame:
    """
    Construct field-relative driver/race pace observations.

    Restrict observations to the configured modern model period,
    retain comparable laps, and aggregate median lap residuals
    for each driver and race.

    Pace scores are robustly standardised, mean-centred and
    clipped within each race. Reliability weights depend on
    the number of comparable laps.

    Organisational familiarity is attached separately after
    the canonical driver/race familiarity lookup is constructed.
    """

    valid_races = raw.races[
        (raw.races["year"] >= cfg.modern_floor_year)
        & (raw.races["year"] <= cfg.ceiling_year)
    ][["raceId", "year"]].copy()

    laps = (
        raw.laps[
            [
                "raceId",
                "driverId",
                "lap",
                "milliseconds",
            ]
        ]
        .merge(
            valid_races,
            on="raceId",
            how="inner",
        )
        .merge(
            raw.results[
                [
                    "raceId",
                    "driverId",
                    "constructorId",
                ]
            ].drop_duplicates(
                [
                    "raceId",
                    "driverId",
                    "constructorId",
                ]
            ),
            on=[
                "raceId",
                "driverId",
            ],
            how="inner",
        )
        .copy()
    )

    laps["sec"] = (
        pd.to_numeric(
            laps["milliseconds"],
            errors="coerce",
        )
        / 1000.0
    )

    laps = laps[
        laps["sec"].notna()
        & (laps["sec"] > 40.0)
    ].copy()

    # Keep laps where enough of the field is represented.
    lap_counts = (
        laps
        .groupby(["raceId", "lap"])["driverId"]
        .transform("nunique")
    )

    laps = laps[
        lap_counts >= cfg.min_drivers_per_lap
    ].copy()

    laps["field_lap_median"] = (
        laps
        .groupby(["raceId", "lap"])["sec"]
        .transform("median")
    )

    laps["lap_resid"] = (
        laps["sec"] - laps["field_lap_median"]
    )

    driver_race = laps.groupby(
        [
            "raceId",
            "year",
            "driverId",
            "constructorId",
        ],
        as_index=False,
    ).agg(
        raw_pace=(
            "lap_resid",
            "median",
        ),
        n_comparable_laps=(
            "lap_resid",
            "size",
        ),
    )

    driver_race = driver_race[
        driver_race["n_comparable_laps"]
        >= cfg.min_clean_laps
    ].copy()

    rows = []

    for race_id, grp in driver_race.groupby("raceId"):

        if len(grp) < cfg.min_field_drivers:
            continue

        g = grp.copy()

        # Lower residual is better.
        raw_score = -g["raw_pace"].to_numpy(dtype=float)

        scale = robust_scale(raw_score)

        y = (
            raw_score - np.median(raw_score)
        ) / scale

        # Mean-centre before clipping.
        y = y - y.mean()

        y = np.clip(
            y,
            -4.0,
            4.0,
        )

        reliability = np.clip(
            g["n_comparable_laps"].to_numpy(dtype=float)
            / 30.0,
            0.60,
            1.40,
        )

        for (_, r), yy, ww in zip(
            g.iterrows(),
            y,
            reliability,
        ):

            rows.append(
                {
                    "raceId": int(r["raceId"]),
                    "year": int(r["year"]),
                    "driverId": int(r["driverId"]),
                    "driver": raw.driver_ref.get(
                        int(r["driverId"]),
                        str(int(r["driverId"])),
                    ),
                    "constructorId": int(r["constructorId"]),
                    "y_pace": float(yy),
                    "pace_weight": float(ww),
                    "n_comparable_laps": int(
                        r["n_comparable_laps"]
                    ),
                }
            )

    return pd.DataFrame(
        rows,
        columns=PACE_COLUMNS,
    )


def build_lap_relative_pace(
    raw: RawTables,
    driver_event_cov: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """
    Construct complete race pace observations.

    Build field-relative pace scores and reliability weights,
    then attach canonical organisational familiarity centred
    within each race.

    The canonical familiarity lookup must already have been
    constructed and validated.
    """

    base = build_base_pace(
        raw,
        cfg,
    )

    return attach_centered_familiarity(
        base,
        driver_event_cov,
        ["raceId"],
        label="Race pace",
    )
