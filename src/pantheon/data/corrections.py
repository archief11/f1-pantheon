"""Documented corrections to imported Ergast-compatible data."""

import numpy as np
import pandas as pd

from pantheon.data.ergast import RawTables

MIAMI_YEAR = 2025
MIAMI_ROUND = 6

# Source recorded in Stage 2C: FIA provisional qualifying classification,
# Document 58, 3 May 2025.
MIAMI_FIA_TIMES = {
    "max_verstappen": {
        "q1": "1:26.870",
        "q2": "1:26.643",
        "q3": "1:26.204",
    },
    "norris": {
        "q1": "1:26.955",
        "q2": "1:26.499",
        "q3": "1:26.269",
    },
    "antonelli": {
        "q1": "1:27.077",
        "q2": "1:26.606",
        "q3": "1:26.271",
    },
    "piastri": {
        "q1": "1:27.006",
        "q2": "1:26.269",
        "q3": "1:26.375",
    },
    "russell": {
        "q1": "1:27.014",
        "q2": "1:26.575",
        "q3": "1:26.385",
    },
    "sainz": {
        "q1": "1:27.098",
        "q2": "1:26.847",
        "q3": "1:26.569",
    },
    "albon": {
        "q1": "1:27.042",
        "q2": "1:26.855",
        "q3": "1:26.682",
    },
    "leclerc": {
        "q1": "1:27.417",
        "q2": "1:26.948",
        "q3": "1:26.754",
    },
    "ocon": {
        "q1": "1:27.450",
        "q2": "1:26.967",
        "q3": "1:26.824",
    },
    "tsunoda": {
        "q1": "1:27.298",
        "q2": "1:26.959",
        "q3": "1:26.943",
    },
    "hadjar": {
        "q1": "1:27.301",
        "q2": "1:26.987",
        "q3": np.nan,
    },
    "hamilton": {
        "q1": "1:27.279",
        "q2": "1:27.006",
        "q3": np.nan,
    },
    "bortoleto": {
        "q1": "1:27.343",
        "q2": "1:27.151",
        "q3": np.nan,
    },
    "doohan": {
        "q1": "1:27.422",
        "q2": "1:27.186",
        "q3": np.nan,
    },
    "lawson": {
        "q1": "1:27.444",
        "q2": "1:27.363",
        "q3": np.nan,
    },
    "hulkenberg": {
        "q1": "1:27.473",
        "q2": np.nan,
        "q3": np.nan,
    },
    "alonso": {
        "q1": "1:27.604",
        "q2": np.nan,
        "q3": np.nan,
    },
    "gasly": {
        "q1": "1:27.710",
        "q2": np.nan,
        "q3": np.nan,
    },
    "stroll": {
        "q1": "1:27.830",
        "q2": np.nan,
        "q3": np.nan,
    },
    "bearman": {
        "q1": "1:27.999",
        "q2": np.nan,
        "q3": np.nan,
    },
}


def apply_miami_qualifying_correction(raw: RawTables) -> int:
    """Patch Miami qualifying in place and return the number of drivers."""
    races = raw.races.loc[
        (pd.to_numeric(raw.races["year"], errors="coerce") == MIAMI_YEAR)
        & (pd.to_numeric(raw.races["round"], errors="coerce") == MIAMI_ROUND)
    ]
    if len(races) != 1:
        raise RuntimeError(f"Expected exactly one 2025 Miami race row, found {len(races)}.")
    race_id = int(races["raceId"].iloc[0])
    driver_ids = dict(zip(
        raw.drivers["driverRef"].astype(str),
        pd.to_numeric(raw.drivers["driverId"], errors="coerce").astype(int),
    ))
    missing = sorted(set(MIAMI_FIA_TIMES) - set(driver_ids))
    if missing:
        raise RuntimeError("Miami FIA patch contains unknown driver refs: " + ", ".join(missing))

    # Work on a copy so a failed validation cannot leave a partial patch.
    qualifying = raw.qualifying.copy(deep=True)
    for driver, times in MIAMI_FIA_TIMES.items():
        mask = (qualifying["raceId"] == race_id) & (qualifying["driverId"] == driver_ids[driver])
        count = int(mask.sum())
        if count != 1:
            raise RuntimeError(f"Expected one Miami qualifying row for {driver}; found {count}.")
        for session, value in times.items():
            qualifying.loc[mask, session] = value

    miami = qualifying.loc[qualifying["raceId"] == race_id]
    counts = {session: int(miami[session].notna().sum()) for session in ("q1", "q2", "q3")}
    if counts != {"q1": 20, "q2": 15, "q3": 10}:
        raise RuntimeError(f"Unexpected Miami qualifying session counts: {counts}")
    raw.qualifying = qualifying
    return len(MIAMI_FIA_TIMES)
