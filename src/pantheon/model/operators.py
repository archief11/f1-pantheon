"""Mathematical operators for the joint driver-constructor model."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from pantheon.model.indexing import (
    CenteringWeights,
    StateIndex,
)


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


def build_gap_aware_driver_drift_operator(
    idx: StateIndex,
    rho: float,
) -> np.ndarray:
    """Construct the gap-aware driver-season drift operator.

    Each driver's first modelled season has zero drift.
    Subsequent seasons introduce one independent innovation,
    with persistence and innovation variance adjusted for the
    calendar-year gap since the previous modelled season.

    Rows follow the active driver-season state ordering.
    Columns follow driver ordering and chronological transition
    ordering within each driver.

    The returned operator excludes the estimated drift scale,
    which is applied separately during model construction.
    """

    n_dy = len(idx.active_driver_years)

    driver_years = {}

    for d, y in idx.active_driver_years:

        driver_years.setdefault(
            d,
            [],
        ).append(int(y))

    for d in driver_years:

        driver_years[d].sort()

    transitions = []

    for d in idx.unique_drivers:

        years = driver_years[d]

        for j in range(1, len(years)):

            transitions.append((d, j))

    step_map = {
        key: i
        for i, key in enumerate(transitions)
    }

    n_steps = len(transitions)

    L = np.zeros(
        (n_dy, n_steps),
        dtype=float,
    )

    for d in idx.unique_drivers:

        years = driver_years[d]

        if len(years) <= 1:

            continue

        coeff_prev = np.zeros(
            n_steps,
            dtype=float,
        )

        for j in range(1, len(years)):

            gap = years[j] - years[j - 1]

            decay = rho ** gap

            if np.isclose(rho, 1.0):

                gap_scale = np.sqrt(gap)

            else:

                gap_scale = np.sqrt(
                    (1.0 - rho ** (2 * gap))
                    / (1.0 - rho ** 2)
                )

            coeff_now = decay * coeff_prev

            p = step_map[(d, j)]

            coeff_now[p] += gap_scale

            dy = idx.dy_map[(d, years[j])]

            L[dy, :] = coeff_now

            coeff_prev = coeff_now

    return L


@dataclass(frozen=True, eq=False)
class ModelOperators:
    """Sparse mathematical operators for the joint Bayesian model.

    All matrices use float64 CSR storage and preserve the
    state ordering defined by StateIndex.

    The container is shallowly frozen. Its sparse matrices
    should be treated as read-only by downstream consumers.
    """

    L_driver: sp.csr_matrix
    P_driver: sp.csr_matrix
    P_car: sp.csr_matrix

    @property
    def n_driver_years(self) -> int:

        return self.L_driver.shape[0]

    @property
    def n_driver_transitions(self) -> int:

        return self.L_driver.shape[1]

    @property
    def n_constructor_years(self) -> int:

        return self.P_car.shape[0]

    @property
    def total_nnz(self) -> int:

        return int(
            self.L_driver.nnz
            + self.P_driver.nnz
            + self.P_car.nnz
        )

    def as_dict(self) -> dict[str, sp.csr_matrix]:
        """Return a fresh mapping of the three sparse operators."""

        return {
            "L_driver": self.L_driver,
            "P_driver": self.P_driver,
            "P_car": self.P_car,
        }


def build_model_operators(
    idx: StateIndex,
    weights: CenteringWeights,
    *,
    rho: float,
) -> ModelOperators:
    """Construct the three sparse joint-model operators.

    The original production arithmetic is preserved by
    constructing each dense operator using the extracted
    mathematical functions, then converting it to float64 CSR.

    No PyTensor variables are created here. Symbolic conversion
    belongs to the Bayesian model construction layer.
    """

    L_driver = sp.csr_matrix(
        build_gap_aware_driver_drift_operator(
            idx,
            rho,
        ),
        dtype=np.float64,
    )

    P_driver = sp.csr_matrix(
        weighted_centering_matrix(
            idx.active_driver_years,
            weights.dy_weight,
        ),
        dtype=np.float64,
    )

    P_car = sp.csr_matrix(
        weighted_centering_matrix(
            idx.active_constructor_years,
            weights.csy_weight,
        ),
        dtype=np.float64,
    )

    return ModelOperators(
        L_driver=L_driver,
        P_driver=P_driver,
        P_car=P_car,
    )
