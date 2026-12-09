"""Historical ranking preparation for the Pantheon model.

Pack variable-length historical race and qualifying rankings
into rectangular NumPy arrays for the vectorised
Plackett-Luce likelihood.

The production ranking order, padding conventions and mask
semantics are preserved from the original v2.2 notebook.

Historical tied ranks retain the original sequential ordering.
No tie-aware likelihood adjustment is introduced here.
"""

import numpy as np
import pandas as pd


def pack_rankings(
    df: pd.DataFrame,
) -> dict[str, np.ndarray | int]:
    """
    Pack variable-length race rankings into fixed arrays.

    Input rows must contain:
      raceId, year, rank_value, dy, csy, tenure_c

    Within each race, lower rank_value is better.
    """
    groups = []

    for race_id, grp in df.groupby(
        "raceId",
        sort=True,
    ):
        g = grp.sort_values("rank_value").copy()

        if len(g) < 2:
            continue

        groups.append(
            {
                "raceId": int(race_id),
                "year": int(g["year"].iloc[0]),
                "dy": g["dy"].to_numpy(dtype=np.int64),
                "csy": g["csy"].to_numpy(dtype=np.int64),
                "tenure": g["tenure_c"].to_numpy(dtype=float),
            }
        )

    if not groups:
        raise ValueError("No historical ranking groups supplied.")

    n_races = len(groups)

    max_field = max(len(g["dy"]) for g in groups)

    dy = np.zeros(
        (n_races, max_field),
        dtype=np.int64,
    )

    csy = np.zeros(
        (n_races, max_field),
        dtype=np.int64,
    )

    tenure = np.zeros(
        (n_races, max_field),
        dtype=float,
    )

    valid = np.zeros(
        (n_races, max_field),
        dtype=bool,
    )

    choice = np.zeros(
        (n_races, max_field),
        dtype=bool,
    )

    race_ids = np.zeros(
        n_races,
        dtype=np.int64,
    )

    years = np.zeros(
        n_races,
        dtype=np.int64,
    )

    for i, group in enumerate(groups):
        n = len(group["dy"])

        dy[i, :n] = group["dy"]
        csy[i, :n] = group["csy"]
        tenure[i, :n] = group["tenure"]
        valid[i, :n] = True

        # The final remaining competitor contributes
        # probability 1, so only n-1 choices matter.
        choice[i, : n - 1] = True

        race_ids[i] = group["raceId"]

        years[i] = group["year"]

    # candidate_mask[k, j] is True when competitor j
    # remains available when selecting observed position k.
    candidate_mask = np.triu(
        np.ones(
            (
                max_field,
                max_field,
            ),
            dtype=bool,
        )
    )

    return {
        "dy": dy,
        "csy": csy,
        "tenure": tenure,
        "valid": valid,
        "choice": choice,
        "candidate_mask": candidate_mask,
        "raceId": race_ids,
        "year": years,
        "n_races": n_races,
        "max_field": max_field,
    }
