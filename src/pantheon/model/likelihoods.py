"""Symbolic likelihood expressions for the Pantheon model.

The historical Plackett-Luce implementation is extracted from
the validated Round 21 production notebook without statistical
or arithmetic changes.

Ranking preparation is handled separately by model.rankings.
This module constructs symbolic expressions without creating
a PyMC model or performing inference.
"""

import numpy as np
import pytensor.tensor as pt


def plackett_luce_logp_vectorized(
    packed,
    alpha_dy,
    car_csy,
    gamma_tenure,
    temperature,
):
    """
    Vectorized Plackett-Luce log-likelihood.

    Rows = races.
    Columns = observed order, best -> worst.
    """
    dy = pt.constant(packed["dy"])

    csy = pt.constant(packed["csy"])

    tenure = pt.constant(packed["tenure"])

    valid = pt.constant(packed["valid"])

    choice = pt.constant(packed["choice"])

    candidate_mask = pt.constant(packed["candidate_mask"])

    score = alpha_dy[dy] + car_csy[csy] + gamma_tenure * tenure

    # Multiplication by inverse temperature avoids the
    # problematic vector/scalar division rewrite.
    inv_temperature = 1.0 / temperature

    z = score * inv_temperature

    allowed = (
        candidate_mask[
            None,
            :,
            :,
        ]
        & valid[
            :,
            None,
            :,
        ]
    )

    candidate_scores = pt.where(
        allowed,
        z[:, None, :],
        -1.0e30,
    )

    log_denom = pt.logsumexp(
        candidate_scores,
        axis=2,
    )

    raw_terms = z - log_denom

    terms = pt.where(
        choice,
        raw_terms,
        0.0,
    )

    return pt.sum(terms)


def student_t_contrast_mean(
    alpha_dy,
    dy_a,
    dy_b,
    gamma_tenure,
    tenure_diff,
):
    """Construct the symbolic teammate contrast mean."""
    return (
        alpha_dy[dy_a]
        - alpha_dy[dy_b]
        + gamma_tenure * tenure_diff
    )


def student_t_level_mean(
    alpha_dy,
    car_csy,
    dy_a,
    dy_b,
    csy,
    gamma_tenure,
    tenure_mean,
):
    """Construct the symbolic teammate level mean."""
    return (
        0.5 * (alpha_dy[dy_a] + alpha_dy[dy_b])
        + car_csy[csy]
        + gamma_tenure * tenure_mean
    )


def student_t_fixed_scale(
    weights: np.ndarray,
) -> np.ndarray:
    """Calculate the fixed inverse square-root observation scales."""
    return 1.0 / np.sqrt(weights)


def student_t_observation_scale(
    sigma,
    fixed_scale,
):
    """Construct the symbolic observation-specific Student-t scale."""
    return sigma * pt.constant(fixed_scale)
