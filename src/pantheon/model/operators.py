"""Mathematical operators for the joint driver-constructor model."""

import numpy as np


def weighted_centering_matrix(
    keys: list[tuple[str | int, int]],
    weights: np.ndarray,
) -> np.ndarray:
    """Construct an observation-weighted seasonal centring projection.

    Parameters
    ----------
    keys
        Ordered state identifiers and corresponding seasons.
    weights
        Unnormalised observation weights aligned with keys.

    Returns
    -------
    np.ndarray
        Dense seasonal centring projection in the original
        state ordering.

    Notes
    -----
    Each season is centred independently. If any seasonal
    weight is nonfinite, or the seasonal weight sum is
    nonpositive, uniform weights are used for that season.

    The original production notebook arithmetic is preserved.
    """

    n = len(keys)

    P = np.eye(
        n,
        dtype=float,
    )

    years = np.array(
        [year for _, year in keys],
        dtype=int,
    )

    weights = np.asarray(
        weights,
        dtype=float,
    )

    for year in np.unique(years):

        ids = np.where(
            years == year
        )[0]

        w = weights[ids].copy()

        if not np.all(np.isfinite(w)) or w.sum() <= 0:

            w = np.ones(
                len(ids),
                dtype=float,
            )

        w /= w.sum()

        P[np.ix_(ids, ids)] -= (
            np.ones((len(ids), 1))
            @ w[None, :]
        )

    return P
