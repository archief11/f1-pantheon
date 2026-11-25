import numpy as np
import pandas as pd

from pantheon.config import Config
from pantheon.data.ergast import RawTables
from pantheon.features.familiarity import attach_centered_familiarity
from pantheon.features.utils import (
    parse_lap_time,
    robust_scale,
)


QUALIFYING_COLUMNS = (
    "raceId",
    "year",
    "session",
    "driverId",
    "driver",
    "constructorId",
    "y_quali",
    "quali_weight",
)


QUALIFYING_SESSIONS = (
    "q1",
    "q2",
    "q3",
)


# ==========================================================
# Base timed qualifying observations
# ==========================================================


def build_base_qualifying(
    raw: RawTables,
    cfg: Config,
) -> pd.DataFrame:
    """
    Construct standardised timed qualifying observations.

    Qualifying times are parsed and filtered independently
    for each race and session. Valid session times are
    converted into relative performance scores using the
    session median and robust scale.

    Scores are arithmetic-centred within each session and
    clipped to the interval [-4, 4].

    Each retained observation receives the inverse of the
    driver's retained session count at that Grand Prix.

    Organisational familiarity is attached separately.

    Parameters
    ----------
    raw
        Raw historical and live Formula 1 tables.

    cfg
        Model configuration defining the modern modelling
        period.

    Returns
    -------
    pd.DataFrame
        Driver-session qualifying observations without
        organisational familiarity columns.
    """

    q = raw.qualifying.copy()

    q = q.merge(
        raw.races[["raceId", "year"]],
        on="raceId",
        how="left",
    )

    q = q[
        (q["year"] >= cfg.modern_floor_year)
        & (q["year"] <= cfg.ceiling_year)
    ].copy()

    # Convert recorded qualifying times to seconds.

    for session in QUALIFYING_SESSIONS:

        col = f"{session}_sec"

        if session in q.columns:

            q[col] = q[session].apply(
                parse_lap_time
            )

        else:

            q[col] = np.nan

    min_session_field = {
        "q1": 8,
        "q2": 5,
        "q3": 5,
    }

    rows = []

    # Construct independent race/session observations.

    for race_id, race_grp in q.groupby("raceId"):

        year = int(
            race_grp["year"].iloc[0]
        )

        for session in QUALIFYING_SESSIONS:

            col = f"{session}_sec"

            g = race_grp[
                race_grp[col].notna()
                & (race_grp[col] > 40.0)
            ].copy()

            if len(g) < min_session_field[session]:

                continue

            times = g[col].to_numpy(
                dtype=float
            )

            raw_score = -(
                times - np.median(times)
            )

            scale = robust_scale(
                raw_score
            )

            y = raw_score / scale

            y = y - y.mean()

            y = np.clip(
                y,
                -4.0,
                4.0,
            )

            for (_, r), yy in zip(
                g.iterrows(),
                y,
            ):

                rows.append(
                    {
                        "raceId": int(r["raceId"]),
                        "year": year,
                        "session": session,
                        "driverId": int(r["driverId"]),
                        "driver": raw.driver_ref.get(
                            int(r["driverId"]),
                            str(int(r["driverId"])),
                        ),
                        "constructorId": int(
                            r["constructorId"]
                        ),
                        "y_quali": float(yy),
                    }
                )

    df = pd.DataFrame(
        rows,
        columns=QUALIFYING_COLUMNS[:-1],
    )

    # Equalise total nominal qualifying weight by
    # driver and Grand Prix across retained sessions.

    n_sessions = (
        df.groupby(
            [
                "raceId",
                "driverId",
            ]
        )["session"]
        .transform("count")
        .astype(float)
    )

    df["quali_weight"] = 1.0 / n_sessions

    return df


# ==========================================================
# Complete timed qualifying observations
# ==========================================================


def build_timed_qualifying(
    raw: RawTables,
    driver_event_cov: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """
    Construct complete timed qualifying observations.

    Base qualifying performance scores and observation
    weights are constructed independently of organisational
    familiarity.

    Canonical familiarity is subsequently attached using
    driver and Grand Prix identifiers and arithmetic-centred
    within each race/session group.

    Parameters
    ----------
    raw
        Raw historical and live Formula 1 tables.

    driver_event_cov
        Canonical driver/GP organisational familiarity
        lookup.

    cfg
        Model configuration defining the modern modelling
        period.

    Returns
    -------
    pd.DataFrame
        Complete driver-session qualifying observations,
        including raw and centred familiarity.
    """

    base = build_base_qualifying(
        raw,
        cfg,
    )

    return attach_centered_familiarity(
        base,
        driver_event_cov,
        ["raceId", "session"],
        label="Timed qualifying",
    )
