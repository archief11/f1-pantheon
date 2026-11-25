"""Construction of modern teammate contrast and level observations."""

import pandas as pd


PAIR_COLUMNS = (
    "raceId",
    "year",
    "constructorId",
    "driver_a",
    "driver_b",
    "driverId_a",
    "driverId_b",
)


def build_pair_and_level_data(
    df: pd.DataFrame,
    *,
    y_col: str,
    individual_weight_col: str,
    session_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct paired contrast and level observations.

    Observations are grouped by race, year and constructor,
    with an optional additional session grouping.

    Only groups containing exactly two rows and two distinct
    drivers are retained. Drivers are ordered by ascending
    numeric driver ID to establish a deterministic orientation.

    Contrast observations contain the difference in performance
    and centred organisational familiarity between drivers.

    Level observations contain the arithmetic mean of performance
    and centred organisational familiarity.

    Both outputs initially receive the harmonic mean of the
    individual observation reliability weights. Any subsequent
    observation-specific weighting is applied by the caller.

    The input DataFrame is not modified.
    """

    group_cols = [
        "raceId",
        "year",
        "constructorId",
    ]

    pair_columns = list(PAIR_COLUMNS)

    if session_col is not None:
        group_cols.append(session_col)
        pair_columns.append(session_col)

    contrast_rows = []
    level_rows = []

    for _, grp in df.groupby(group_cols):

        g = grp.sort_values("driverId").copy()

        if g["driverId"].nunique() != 2 or len(g) != 2:
            continue

        a = g.iloc[0]
        b = g.iloc[1]

        wa = float(a[individual_weight_col])
        wb = float(b[individual_weight_col])

        # Harmonic mean of individual reliability weights.
        pair_reliability = 2.0 / (1.0 / wa + 1.0 / wb)

        base = {
            "raceId": int(a["raceId"]),
            "year": int(a["year"]),
            "constructorId": int(a["constructorId"]),
            "driver_a": a["driver"],
            "driver_b": b["driver"],
            "driverId_a": int(a["driverId"]),
            "driverId_b": int(b["driverId"]),
        }

        if session_col is not None:
            base[session_col] = a[session_col]

        contrast_rows.append(
            {
                **base,
                "y": float(a[y_col] - b[y_col]),
                "tenure_diff": float(
                    a["tenure_c"] - b["tenure_c"]
                ),
                "weight": pair_reliability,
            }
        )

        level_rows.append(
            {
                **base,
                "y": float(
                    0.5 * (a[y_col] + b[y_col])
                ),
                "tenure_mean": float(
                    0.5 * (a["tenure_c"] + b["tenure_c"])
                ),
                "weight": pair_reliability,
            }
        )

    contrast = pd.DataFrame(
        contrast_rows,
        columns=pair_columns + [
            "y",
            "tenure_diff",
            "weight",
        ],
    )

    level = pd.DataFrame(
        level_rows,
        columns=pair_columns + [
            "y",
            "tenure_mean",
            "weight",
        ],
    )

    return contrast, level


def build_pace_observations(
    df_pace: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct race-pace contrast and level observations.

    Both outputs retain the harmonic mean of the individual
    race-pace reliability weights.
    """

    return build_pair_and_level_data(
        df_pace,
        y_col="y_pace",
        individual_weight_col="pace_weight",
    )


def build_qualifying_observations(
    df_quali: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct qualifying contrasts and Q1 level observations.

    Qualifying contrasts include all eligible common sessions.

    Contrast weights are normalised within each race and
    constructor so that the total nominal weight across common
    qualifying sessions is one.

    Level observations are restricted to Q1 and receive unit
    weights. The original filtered row indices are preserved.
    """

    q_contrast, q_level_all = build_pair_and_level_data(
        df_quali,
        y_col="y_quali",
        individual_weight_col="quali_weight",
        session_col="session",
    )

    # Prevent multiple common qualifying sessions from
    # multiplying a constructor's nominal contrast weight.
    n_common_sessions = (
        q_contrast.groupby(
            [
                "raceId",
                "constructorId",
            ]
        )["session"]
        .transform("count")
        .astype(float)
    )

    q_contrast["weight"] = 1.0 / n_common_sessions

    # Q1 anchors the team's whole-grid qualifying level.
    q1_level = q_level_all[
        q_level_all["session"] == "q1"
    ].copy()

    q1_level["weight"] = 1.0

    return q_contrast, q1_level


def build_modern_observations(
    df_pace: pd.DataFrame,
    df_quali: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Construct all four modern likelihood feature tables.

    The input tables must contain driver-level performance
    observations and centred organisational familiarity.

    Returned tables contain feature values only. Driver-season
    and constructor-season model indices are attached separately
    during model input construction.

    Neither input DataFrame is modified.
    """

    pace_contrast, pace_level = build_pace_observations(
        df_pace
    )

    q_contrast, q1_level = build_qualifying_observations(
        df_quali
    )

    return {
        "pace_contrast": pace_contrast,
        "pace_level": pace_level,
        "q_contrast": q_contrast,
        "q1_level": q1_level,
    }
