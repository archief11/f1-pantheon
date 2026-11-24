
"""Shared transformations for Ergast-compatible data augmentation."""

import numpy as np
import pandas as pd


def finite_int(value, default=None):
    """Convert a numeric value to an integer, with a fallback."""

    try:
        if value is None or value == "":
            return default

        return int(float(value))

    except (TypeError, ValueError):
        return default


def lap_time_to_ms(time_string):
    """Convert a formatted lap time into milliseconds."""

    if (
        not isinstance(time_string, str)
        or not time_string.strip()
    ):
        return np.nan

    try:
        parts = [
            float(x)
            for x in time_string.strip().split(":")
        ]

        if len(parts) == 2:
            seconds = 60.0 * parts[0] + parts[1]

        elif len(parts) == 3:
            seconds = (
                3600.0 * parts[0]
                + 60.0 * parts[1]
                + parts[2]
            )

        else:
            return np.nan

        return int(round(seconds * 1000.0))

    except ValueError:
        return np.nan


def max_numeric_id(df, column):
    """Return the largest numeric identifier in a table."""

    if column not in df.columns or len(df) == 0:
        return 0

    x = pd.to_numeric(
        df[column],
        errors="coerce",
    )

    if not x.notna().any():
        return 0

    return int(x.max())


def align_columns(rows, reference_df):
    """Align new records to an existing DataFrame schema."""

    df = pd.DataFrame(rows)

    for column in reference_df.columns:
        if column not in df.columns:
            df[column] = np.nan

    return df[reference_df.columns].copy()


def append_unique(base, addition, subset):
    """Append records, retaining existing rows on duplicate keys."""

    if len(addition) == 0:
        return base.copy()

    out = pd.concat(
        [base, addition],
        ignore_index=True,
        sort=False,
    )

    out = out.drop_duplicates(
        subset=subset,
        keep="first",
    ).reset_index(drop=True)

    return out
