"""Mathematical tests for the Pantheon likelihood expressions.

These tests require no local numerical benchmarks, network access,
joint PyMC model construction or posterior sampling.

Historical likelihood references are evaluated independently using
sequential Plackett-Luce probabilities and SciPy.
"""

import itertools
import math

import numpy as np
import pandas as pd
import pytest
import pytensor
import pytensor.tensor as pt

from scipy.special import logsumexp

from pantheon.model.likelihoods import (
    plackett_luce_logp_vectorized,
)

from pantheon.model.rankings import pack_rankings


# ==========================================================
# Historical likelihood configuration
# ==========================================================


HISTORICAL_ATOL = 1e-10

HISTORICAL_STRESS_ATOL = 1e-7

HISTORICAL_TEMPERATURES = (
    0.1,
    0.5,
    1.0,
    1.5,
    2.0,
    10.0,
)

HISTORICAL_POPULATIONS = (
    (2,),
    (3,),
    (4,),
    (8,),
    (28,),
    (2, 3, 8),
    (8, 3, 2),
    (14, 20, 28),
    (4, 4, 4),
    (2, 28, 3, 14, 8),
    (2,) * 20,
)


# ==========================================================
# Independent ranking construction
# ==========================================================


def make_historical_pack(races, *, padding=0):
    """Construct a ranking pack independently of production packing.

    Each race is represented by an ordered sequence of
    (driver state, constructor state, centred familiarity) tuples.
    """

    assert races
    assert all(len(race) >= 2 for race in races)

    n_races = len(races)

    max_field = (
        max(len(race) for race in races)
        + padding
    )

    shape = (n_races, max_field)

    dy = np.zeros(shape, dtype=np.int64)

    csy = np.zeros(shape, dtype=np.int64)

    tenure = np.zeros(shape, dtype=np.float64)

    valid = np.zeros(shape, dtype=bool)

    choice = np.zeros(shape, dtype=bool)

    for i, race in enumerate(races):

        for j, (driver, constructor, familiarity) in enumerate(race):

            dy[i, j] = driver

            csy[i, j] = constructor

            tenure[i, j] = familiarity

            valid[i, j] = True

            choice[i, j] = j < len(race) - 1

    candidate_mask = np.array(
        [
            [
                candidate >= position
                for candidate in range(max_field)
            ]
            for position in range(max_field)
        ],
        dtype=bool,
    )

    return {
        "dy": dy,
        "csy": csy,
        "tenure": tenure,
        "valid": valid,
        "choice": choice,
        "candidate_mask": candidate_mask,
        "raceId": np.arange(
            100,
            100 + n_races,
            dtype=np.int64,
        ),
        "year": np.full(
            n_races,
            1988,
            dtype=np.int64,
        ),
        "n_races": n_races,
        "max_field": max_field,
    }


def copy_historical_pack(pack):

    return {
        key: value.copy()
        if isinstance(value, np.ndarray)
        else value
        for key, value in pack.items()
    }


def assert_historical_pack_unchanged(actual, expected):

    assert tuple(actual) == tuple(expected)

    for key in expected:

        if isinstance(expected[key], np.ndarray):

            np.testing.assert_array_equal(
                actual[key],
                expected[key],
                err_msg=key,
            )

            assert (
                actual[key].dtype
                == expected[key].dtype
            )

        else:

            assert actual[key] == expected[key]


def make_historical_population(
    field_sizes,
    *,
    seed=42,
    n_driver_states=40,
    n_constructor_states=15,
):
    """Generate deterministic populations with shared latent states."""

    rng = np.random.default_rng(seed)

    races = []

    for n in field_sizes:

        assert n <= n_driver_states

        drivers = rng.choice(
            n_driver_states,
            size=n,
            replace=False,
        )

        constructors = rng.integers(
            0,
            n_constructor_states,
            size=n,
        )

        tenure = rng.normal(
            size=n,
        )

        races.append(
            [
                (
                    int(driver),
                    int(constructor),
                    float(familiarity),
                )
                for driver, constructor, familiarity in zip(
                    drivers,
                    constructors,
                    tenure,
                )
            ]
        )

    alpha = rng.normal(
        size=n_driver_states,
    ).astype(np.float64)

    car = rng.normal(
        size=n_constructor_states,
    ).astype(np.float64)

    return races, alpha, car


# ==========================================================
# Independent mathematical reference
# ==========================================================


def sequential_historical_reference(
    races,
    alpha,
    car,
    gamma,
    temperature,
):
    """Evaluate each observed choice independently.

    This reference does not use the production candidate mask,
    padding mask, symbolic graph or vectorised implementation.
    """

    result = 0.0

    for race in races:

        scores = np.array(
            [
                (
                    alpha[driver]
                    + car[constructor]
                    + gamma * familiarity
                ) / temperature
                for driver, constructor, familiarity in race
            ],
            dtype=np.float64,
        )

        for position in range(len(scores) - 1):

            remaining = scores[position:]

            result += (
                scores[position]
                - logsumexp(remaining)
            )

    return float(result)


def assert_historical_value(
    actual,
    expected,
    *,
    atol=HISTORICAL_ATOL,
    rtol=0.0,
):

    actual = np.asarray(actual)

    assert actual.shape == ()
    assert actual.dtype == np.float64
    assert np.isfinite(actual)

    assert actual <= atol

    np.testing.assert_allclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
    )


# ==========================================================
# Symbolic graph compilation
# ==========================================================


@pytest.fixture(scope="module")
def historical_evaluator():
    """Compile once per distinct ranking pack within this module."""

    cache = {}

    def evaluate(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    ):

        keys = (
            "dy",
            "csy",
            "tenure",
            "valid",
            "choice",
            "candidate_mask",
        )

        signature = tuple(
            (
                key,
                pack[key].shape,
                pack[key].dtype.str,
                pack[key].tobytes(),
            )
            for key in keys
        )

        if signature not in cache:

            alpha_symbol = pt.dvector(
                "alpha_dy"
            )

            car_symbol = pt.dvector(
                "car_csy"
            )

            gamma_symbol = pt.dscalar(
                "gamma_tenure"
            )

            temperature_symbol = pt.dscalar(
                "temperature"
            )

            expression = (
                plackett_luce_logp_vectorized(
                    pack,
                    alpha_symbol,
                    car_symbol,
                    gamma_symbol,
                    temperature_symbol,
                )
            )

            assert expression.ndim == 0
            assert expression.dtype == "float64"

            cache[signature] = pytensor.function(
                [
                    alpha_symbol,
                    car_symbol,
                    gamma_symbol,
                    temperature_symbol,
                ],
                expression,
            )

        return cache[signature](
            np.asarray(alpha, dtype=np.float64),
            np.asarray(car, dtype=np.float64),
            np.float64(gamma),
            np.float64(temperature),
        )

    yield evaluate

    cache.clear()


@pytest.fixture(scope="module")
def binary_pack():

    return make_historical_pack(
        [
            [
                (0, 0, 0.0),
                (1, 0, 0.0),
            ]
        ]
    )


@pytest.fixture(scope="module")
def mixed_historical_population():

    races, alpha, car = make_historical_population(
        (2, 5, 8, 14),
        seed=42,
    )

    return (
        races,
        make_historical_pack(races),
        alpha,
        car,
    )


# ==========================================================
# 1. Analytical binary probabilities
# ==========================================================


@pytest.mark.parametrize(
    "difference",
    [-20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0],
)
@pytest.mark.parametrize(
    "temperature",
    HISTORICAL_TEMPERATURES,
)
def test_historical_binary_logistic_probability(
    historical_evaluator,
    binary_pack,
    difference,
    temperature,
):

    alpha = np.array(
        [difference, 0.0],
        dtype=np.float64,
    )

    expected = -np.logaddexp(
        0.0,
        -difference / temperature,
    )

    actual = historical_evaluator(
        binary_pack,
        alpha,
        [0.0],
        0.0,
        temperature,
    )

    assert_historical_value(
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "difference",
    [-10.0, -1.0, 0.0, 1.0, 10.0],
)
def test_historical_binary_probabilities_sum_to_one(
    historical_evaluator,
    binary_pack,
    difference,
):

    first = historical_evaluator(
        binary_pack,
        [difference, 0.0],
        [0.0],
        0.0,
        1.5,
    )

    second = historical_evaluator(
        binary_pack,
        [0.0, difference],
        [0.0],
        0.0,
        1.5,
    )

    np.testing.assert_allclose(
        np.exp(first) + np.exp(second),
        1.0,
        atol=1e-12,
        rtol=0,
    )


# ==========================================================
# 2. Equal-strength rankings
# ==========================================================


@pytest.mark.parametrize(
    "field_size",
    [2, 3, 4, 8, 14, 20, 28],
)
@pytest.mark.parametrize(
    "temperature",
    [0.1, 1.0, 10.0],
)
def test_historical_equal_strength_log_factorial(
    historical_evaluator,
    field_size,
    temperature,
):

    races = [
        [
            (driver, 0, 0.0)
            for driver in range(field_size)
        ]
    ]

    pack = make_historical_pack(races)

    actual = historical_evaluator(
        pack,
        np.full(field_size, 2.5),
        [3.0],
        0.0,
        temperature,
    )

    expected = -math.lgamma(
        field_size + 1
    )

    assert_historical_value(
        actual,
        expected,
    )


# ==========================================================
# 3. Independent sequential reference
# ==========================================================


@pytest.mark.parametrize(
    "field_sizes",
    HISTORICAL_POPULATIONS,
)
@pytest.mark.parametrize(
    "temperature",
    [0.1, 0.5, 1.5, 10.0],
)
def test_historical_mixed_population_reference(
    historical_evaluator,
    field_sizes,
    temperature,
):

    races, alpha, car = make_historical_population(
        field_sizes,
        seed=42,
    )

    pack = make_historical_pack(races)

    gamma = 0.37

    expected = sequential_historical_reference(
        races,
        alpha,
        car,
        gamma,
        temperature,
    )

    actual = historical_evaluator(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    )

    assert_historical_value(
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "seed",
    range(10),
)
def test_historical_random_latent_parameters(
    historical_evaluator,
    mixed_historical_population,
    seed,
):

    races, pack, _, _ = mixed_historical_population

    rng = np.random.default_rng(seed)

    for _ in range(10):

        alpha = rng.normal(
            size=40,
        )

        car = rng.normal(
            size=15,
        )

        gamma = float(
            rng.normal()
        )

        temperature = float(
            np.exp(
                rng.uniform(-2.0, 2.0)
            )
        )

        expected = sequential_historical_reference(
            races,
            alpha,
            car,
            gamma,
            temperature,
        )

        actual = historical_evaluator(
            pack,
            alpha,
            car,
            gamma,
            temperature,
        )

        assert_historical_value(
            actual,
            expected,
        )


# ==========================================================
# 4. Ranking probability normalisation
# ==========================================================


@pytest.mark.parametrize(
    "field_size",
    [2, 3, 4, 5],
)
@pytest.mark.parametrize(
    "temperature",
    [0.5, 1.5, 3.0],
)
def test_historical_all_permutations_normalise(
    historical_evaluator,
    field_size,
    temperature,
):

    scores = np.linspace(
        -1.5,
        2.0,
        field_size,
    )

    races = [
        [
            (driver, 0, 0.0)
            for driver in range(field_size)
        ]
    ]

    pack = make_historical_pack(races)

    log_probabilities = []

    # Reorder scores rather than compile a separate graph
    # for every possible permutation.

    for permutation in itertools.permutations(
        range(field_size)
    ):

        alpha = scores[
            list(permutation)
        ]

        actual = historical_evaluator(
            pack,
            alpha,
            [0.0],
            0.0,
            temperature,
        )

        expected = sequential_historical_reference(
            races,
            alpha,
            np.zeros(1),
            0.0,
            temperature,
        )

        assert_historical_value(
            actual,
            expected,
        )

        log_probabilities.append(
            float(actual)
        )

    assert len(log_probabilities) == math.factorial(
        field_size
    )

    np.testing.assert_allclose(
        logsumexp(log_probabilities),
        0.0,
        atol=1e-12,
        rtol=0,
    )


# ==========================================================
# 5. Driver, constructor and familiarity contributions
# ==========================================================


@pytest.mark.parametrize(
    "effect",
    ["driver", "constructor", "familiarity"],
)
@pytest.mark.parametrize(
    "difference",
    [-5.0, -1.0, 0.0, 1.0, 5.0],
)
def test_historical_isolated_score_contribution(
    historical_evaluator,
    effect,
    difference,
):

    races = [
        [
            (0, 0, 0.5),
            (1, 1, -0.5),
        ]
    ]

    pack = make_historical_pack(races)

    alpha = np.zeros(2)

    car = np.zeros(2)

    gamma = 0.0

    if effect == "driver":

        alpha[0] = difference

    elif effect == "constructor":

        car[0] = difference

    else:

        gamma = difference

    temperature = 1.5

    expected = -np.logaddexp(
        0.0,
        -difference / temperature,
    )

    actual = historical_evaluator(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    )

    assert_historical_value(
        actual,
        expected,
    )


# ==========================================================
# 6. Translation and scale invariance
# ==========================================================


@pytest.mark.parametrize(
    "shift",
    [-1000.0, -10.0, 0.0, 10.0, 1000.0],
)
@pytest.mark.parametrize(
    "component",
    ["driver", "constructor", "both"],
)
def test_historical_common_score_translation(
    historical_evaluator,
    mixed_historical_population,
    shift,
    component,
):

    _, pack, alpha, car = mixed_historical_population

    baseline = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    shifted_alpha = alpha.copy()

    shifted_car = car.copy()

    if component in ("driver", "both"):

        shifted_alpha += shift

    if component in ("constructor", "both"):

        shifted_car += shift

    actual = historical_evaluator(
        pack,
        shifted_alpha,
        shifted_car,
        0.4,
        1.5,
    )

    assert_historical_value(
        actual,
        baseline,
    )


@pytest.mark.parametrize(
    "scale",
    [0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0],
)
def test_historical_joint_score_temperature_scaling(
    historical_evaluator,
    mixed_historical_population,
    scale,
):

    _, pack, alpha, car = mixed_historical_population

    baseline = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    actual = historical_evaluator(
        pack,
        scale * alpha,
        scale * car,
        scale * 0.4,
        scale * 1.5,
    )

    assert_historical_value(
        actual,
        baseline,
    )


# ==========================================================
# 7. Race independence and additivity
# ==========================================================


@pytest.mark.parametrize(
    "temperature",
    [0.1, 0.5, 1.5, 10.0],
)
def test_historical_race_log_likelihood_additivity(
    historical_evaluator,
    mixed_historical_population,
    temperature,
):

    races, pack, alpha, car = mixed_historical_population

    combined = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        temperature,
    )

    separate = sum(
        float(
            historical_evaluator(
                make_historical_pack([race]),
                alpha,
                car,
                0.4,
                temperature,
            )
        )
        for race in races
    )

    assert_historical_value(
        combined,
        separate,
    )


def test_historical_race_order_invariance(
    historical_evaluator,
    mixed_historical_population,
):

    races, pack, alpha, car = mixed_historical_population

    baseline = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    reversed_pack = make_historical_pack(
        list(reversed(races))
    )

    actual = historical_evaluator(
        reversed_pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    assert_historical_value(
        actual,
        baseline,
    )


# ==========================================================
# 8. Padding and unused latent states
# ==========================================================


@pytest.mark.parametrize(
    "padding",
    [1, 5, 20],
)
def test_historical_extra_padding_invariance(
    historical_evaluator,
    mixed_historical_population,
    padding,
):

    races, pack, alpha, car = mixed_historical_population

    baseline = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    padded = make_historical_pack(
        races,
        padding=padding,
    )

    actual = historical_evaluator(
        padded,
        alpha,
        car,
        0.4,
        1.5,
    )

    assert_historical_value(
        actual,
        baseline,
    )


@pytest.mark.parametrize(
    "magnitude",
    [-1e12, -1e6, 0.0, 1e6, 1e12],
)
def test_historical_padding_values_do_not_contribute(
    historical_evaluator,
    mixed_historical_population,
    magnitude,
):

    races, pack, alpha, car = mixed_historical_population

    baseline = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    padded = make_historical_pack(
        races,
        padding=3,
    )

    padding_mask = ~padded["valid"]

    padded["dy"][padding_mask] = len(alpha)

    padded["csy"][padding_mask] = len(car)

    padded["tenure"][padding_mask] = magnitude

    extended_alpha = np.append(
        alpha,
        magnitude,
    )

    extended_car = np.append(
        car,
        magnitude,
    )

    actual = historical_evaluator(
        padded,
        extended_alpha,
        extended_car,
        0.4,
        1.5,
    )

    assert_historical_value(
        actual,
        baseline,
    )


@pytest.mark.parametrize(
    "magnitude",
    [-1e12, -1e6, 0.0, 1e6, 1e12],
)
def test_historical_unused_states_do_not_contribute(
    historical_evaluator,
    mixed_historical_population,
    magnitude,
):

    _, pack, alpha, car = mixed_historical_population

    baseline = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    extended_alpha = np.append(
        alpha,
        [magnitude, -magnitude],
    )

    extended_car = np.append(
        car,
        [magnitude, -magnitude],
    )

    actual = historical_evaluator(
        pack,
        extended_alpha,
        extended_car,
        0.4,
        1.5,
    )

    assert_historical_value(
        actual,
        baseline,
    )


# ==========================================================
# 9. Numerical stability
# ==========================================================


@pytest.mark.parametrize(
    "difference",
    [-1e6, -1e4, 1e4, 1e6],
)
@pytest.mark.parametrize(
    "temperature",
    [0.01, 0.1, 1.0, 10.0, 100.0],
)
def test_historical_extreme_binary_scores(
    historical_evaluator,
    binary_pack,
    difference,
    temperature,
):

    expected = -np.logaddexp(
        0.0,
        -difference / temperature,
    )

    actual = historical_evaluator(
        binary_pack,
        [difference, 0.0],
        [0.0],
        0.0,
        temperature,
    )

    assert_historical_value(
        actual,
        expected,
        atol=HISTORICAL_STRESS_ATOL,
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    "scale",
    [100.0, 10000.0],
)
@pytest.mark.parametrize(
    "temperature",
    [0.01, 1.0, 100.0],
)
def test_historical_extreme_mixed_population(
    historical_evaluator,
    mixed_historical_population,
    scale,
    temperature,
):

    races, pack, alpha, car = mixed_historical_population

    alpha = scale * alpha

    car = scale * car

    gamma = scale * 0.4

    expected = sequential_historical_reference(
        races,
        alpha,
        car,
        gamma,
        temperature,
    )

    actual = historical_evaluator(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    )

    assert_historical_value(
        actual,
        expected,
        atol=HISTORICAL_STRESS_ATOL,
        rtol=1e-10,
    )


def test_historical_large_temperature_limit(
    historical_evaluator,
    mixed_historical_population,
):

    races, pack, alpha, car = mixed_historical_population

    actual = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1e8,
    )

    expected = -sum(
        math.lgamma(len(race) + 1)
        for race in races
    )

    assert_historical_value(
        actual,
        expected,
        atol=1e-6,
    )


# ==========================================================
# 10. Historical ranking packer integration
# ==========================================================


@pytest.mark.parametrize(
    "ranks",
    [
        (1, 2, 3, 4),
        (1, 1, 3, 4),
        (1, 2, 2, 4),
        (1, 1, 1, 1),
    ],
)
def test_historical_production_packer_integration(
    historical_evaluator,
    ranks,
):

    df = pd.DataFrame(
        {
            "raceId": [100] * 4,
            "year": [1988] * 4,
            "rank_value": ranks,
            "dy": [2, 0, 3, 1],
            "csy": [0, 1, 0, 1],
            "tenure_c": [
                0.1,
                -0.2,
                0.3,
                -0.2,
            ],
        }
    )

    before = df.copy(deep=True)

    pack = pack_rankings(df)

    # Preserve the original sequential interpretation of ties.
    # This is not a tie-aware Plackett-Luce likelihood.

    ordered = df.sort_values(
        "rank_value"
    )

    races = [
        [
            (
                int(row.dy),
                int(row.csy),
                float(row.tenure_c),
            )
            for row in ordered.itertuples(index=False)
        ]
    ]

    alpha = np.array(
        [0.7, -0.2, 1.1, -0.4]
    )

    car = np.array(
        [0.3, -0.1]
    )

    expected = sequential_historical_reference(
        races,
        alpha,
        car,
        0.4,
        1.5,
    )

    actual = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    assert_historical_value(
        actual,
        expected,
    )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# 11. Input protection and repeatability
# ==========================================================


def test_historical_likelihood_does_not_mutate_inputs(
    historical_evaluator,
    mixed_historical_population,
):

    _, pack, alpha, car = mixed_historical_population

    pack_before = copy_historical_pack(pack)

    alpha_before = alpha.copy()

    car_before = car.copy()

    historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    assert_historical_pack_unchanged(
        pack,
        pack_before,
    )

    np.testing.assert_array_equal(
        alpha,
        alpha_before,
    )

    np.testing.assert_array_equal(
        car,
        car_before,
    )


def test_historical_likelihood_repeatability(
    historical_evaluator,
    mixed_historical_population,
):

    _, pack, alpha, car = mixed_historical_population

    first = historical_evaluator(
        pack,
        alpha,
        car,
        0.4,
        1.5,
    )

    for _ in range(10):

        actual = historical_evaluator(
            pack,
            alpha,
            car,
            0.4,
            1.5,
        )

        np.testing.assert_array_equal(
            actual,
            first,
        )



# ==========================================================
# MODERN STUDENT-T LIKELIHOOD TESTS
# ==========================================================


import pymc as pm

from scipy.special import gammaln
from scipy.stats import t as scipy_student_t

from pantheon.model.likelihoods import (
    student_t_contrast_mean,
    student_t_level_mean,
    student_t_fixed_scale,
    student_t_observation_scale,
)


MODERN_ATOL = 1e-10

MODERN_TOTAL_ATOL = 1e-8

MODERN_NU = 4

MODERN_CHANNELS = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)

MODERN_DEGREES_OF_FREEDOM = (
    0.5,
    1.0,
    2.0,
    4.0,
    10.0,
    30.0,
    100.0,
)


# ==========================================================
# Independent mathematical references
# ==========================================================


def modern_channel_kind(channel):

    if channel in ("pace_contrast", "q_contrast"):

        return "contrast"

    if channel in ("pace_level", "q1_level"):

        return "level"

    raise ValueError(channel)


def modern_reference_mean(
    kind,
    alpha,
    car,
    dy_a,
    dy_b,
    csy,
    gamma,
    tenure,
):
    """Independent row-by-row mean calculation."""

    result = []

    for a, b, k, t in zip(
        dy_a,
        dy_b,
        csy,
        tenure,
    ):

        if kind == "contrast":

            mean = (
                alpha[a]
                - alpha[b]
                + gamma * t
            )

        elif kind == "level":

            mean = (
                (alpha[a] + alpha[b]) / 2.0
                + car[k]
                + gamma * t
            )

        else:

            raise ValueError(kind)

        result.append(mean)

    return np.asarray(
        result,
        dtype=np.float64,
    )


def modern_reference_scale(sigma, weights):

    return sigma / np.sqrt(weights)


def modern_analytical_logpdf(y, mean, scale, nu):
    """Full float64 Student-t mathematical density."""

    nu = np.float64(nu)

    residual = (
        np.asarray(y, dtype=np.float64)
        - mean
    ) / scale

    normalisation = (
        gammaln((nu + 1.0) / 2.0)
        - gammaln(nu / 2.0)
        - 0.5 * np.log(nu * np.pi)
    )

    return (
        normalisation
        - np.log(scale)
        - ((nu + 1.0) / 2.0)
        * np.log1p(residual ** 2 / nu)
    )


def production_student_t_offset(nu=MODERN_NU):
    """Independently reproduce the validated integer-nu offset.

    The production PyMC/PyTensor graph evaluates the two
    gamma-function constants at float32 precision.

    This reference adjustment is not applied to the
    production likelihood itself or frozen benchmark targets.
    """

    nu = np.float64(nu)

    upper = gammaln(
        (nu + 1.0) / 2.0
    )

    lower = gammaln(
        nu / 2.0
    )

    return (
        float(np.float32(upper))
        - float(upper)
        - float(np.float32(lower))
        + float(lower)
    )


def assert_modern_array(
    actual,
    expected,
    *,
    atol=MODERN_ATOL,
    rtol=0.0,
):

    actual = np.asarray(actual)

    expected = np.asarray(expected)

    assert actual.shape == expected.shape

    assert actual.dtype == np.float64

    assert np.isfinite(actual).all()

    np.testing.assert_allclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
    )


# ==========================================================
# Deterministic synthetic populations
# ==========================================================


def make_modern_population(
    n,
    *,
    seed=42,
    n_driver_states=32,
    n_constructor_states=12,
):

    rng = np.random.default_rng(seed)

    dy_a = rng.integers(
        0,
        n_driver_states,
        size=n,
        dtype=np.int64,
    )

    offsets = rng.integers(
        1,
        n_driver_states,
        size=n,
        dtype=np.int64,
    )

    dy_b = (
        dy_a + offsets
    ) % n_driver_states

    return {
        "alpha": rng.normal(
            size=n_driver_states
        ).astype(np.float64),

        "car": rng.normal(
            size=n_constructor_states
        ).astype(np.float64),

        "dy_a": dy_a,

        "dy_b": dy_b,

        "csy": rng.integers(
            0,
            n_constructor_states,
            size=n,
            dtype=np.int64,
        ),

        "tenure": rng.normal(
            size=n
        ).astype(np.float64),

        "weights": rng.uniform(
            0.3,
            1.4,
            size=n,
        ).astype(np.float64),

        "y": rng.normal(
            size=n
        ).astype(np.float64),
    }


def copy_modern_population(population):

    return {
        key: value.copy()
        for key, value in population.items()
    }


def assert_modern_population_unchanged(
    actual,
    expected,
):

    assert tuple(actual) == tuple(expected)

    for key in expected:

        np.testing.assert_array_equal(
            actual[key],
            expected[key],
            err_msg=key,
        )

        assert (
            actual[key].dtype
            == expected[key].dtype
        )


# ==========================================================
# Symbolic graph compilation
# ==========================================================


@pytest.fixture(scope="module")
def modern_evaluator():
    """Compile symbolic means, scales and unnamed densities.

    No joint PyMC model is constructed.

    Graphs are cached by observation structure, fixed
    scales and degrees-of-freedom representation.
    """

    cache = {}

    def evaluate(
        kind,
        population,
        gamma,
        sigma,
        nu,
    ):

        dy_a = population["dy_a"]

        dy_b = population["dy_b"]

        csy = population["csy"]

        tenure = population["tenure"]

        weights = population["weights"]

        fixed_scale = student_t_fixed_scale(
            weights
        )

        signature = (
            kind,
            type(nu),
            float(nu),
            tuple(
                (
                    array.shape,
                    array.dtype.str,
                    array.tobytes(),
                )
                for array in (
                    dy_a,
                    dy_b,
                    csy,
                    tenure,
                    weights,
                )
            ),
        )

        if signature not in cache:

            alpha_symbol = pt.dvector(
                "alpha_dy"
            )

            car_symbol = pt.dvector(
                "car_csy"
            )

            gamma_symbol = pt.dscalar(
                "gamma_tenure"
            )

            sigma_symbol = pt.dscalar(
                "sigma"
            )

            y_symbol = pt.dvector(
                "y"
            )

            if kind == "contrast":

                mean = student_t_contrast_mean(
                    alpha_symbol,
                    dy_a,
                    dy_b,
                    gamma_symbol,
                    tenure,
                )

                inputs = [
                    alpha_symbol,
                    gamma_symbol,
                    sigma_symbol,
                    y_symbol,
                ]

            elif kind == "level":

                mean = student_t_level_mean(
                    alpha_symbol,
                    car_symbol,
                    dy_a,
                    dy_b,
                    csy,
                    gamma_symbol,
                    tenure,
                )

                inputs = [
                    alpha_symbol,
                    car_symbol,
                    gamma_symbol,
                    sigma_symbol,
                    y_symbol,
                ]

            else:

                raise ValueError(kind)

            scale = student_t_observation_scale(
                sigma_symbol,
                fixed_scale,
            )

            logpdf = pm.logp(
                pm.StudentT.dist(
                    nu=nu,
                    mu=mean,
                    sigma=scale,
                ),
                y_symbol,
            )

            assert mean.ndim == 1

            assert scale.ndim == 1

            assert logpdf.ndim == 1

            assert mean.dtype == "float64"

            assert scale.dtype == "float64"

            assert logpdf.dtype == "float64"

            cache[signature] = pytensor.function(
                inputs,
                [
                    mean,
                    scale,
                    logpdf,
                    pt.sum(logpdf),
                ],
            )

        arguments = [
            population["alpha"]
        ]

        if kind == "level":

            arguments.append(
                population["car"]
            )

        arguments.extend(
            [
                np.float64(gamma),
                np.float64(sigma),
                population["y"],
            ]
        )

        return cache[signature](
            *arguments
        )

    yield evaluate

    cache.clear()


@pytest.fixture(
    scope="module",
    params=[1, 8, 128, 1024],
)
def modern_population(request):

    return make_modern_population(
        request.param,
        seed=42,
    )


@pytest.fixture(scope="module")
def small_modern_population():

    return make_modern_population(
        8,
        seed=42,
    )


@pytest.fixture(scope="module")
def mixed_modern_population():

    return make_modern_population(
        128,
        seed=123,
    )


# ==========================================================
# 1. Fixed inverse square-root scales
# ==========================================================


@pytest.mark.parametrize(
    "weights",
    [
        [1.0],
        [0.25, 1.0, 4.0],
        [0.6, 0.8, 1.0, 1.2, 1.4],
        [1.0 / 3.0, 0.5, 1.0],
        [1.0] * 20,
        [1e-12, 1e-6, 1.0, 1e6, 1e12],
    ],
)
def test_modern_fixed_scale_reference(weights):

    weights = np.asarray(
        weights,
        dtype=np.float64,
    )

    before = weights.copy()

    actual = student_t_fixed_scale(
        weights
    )

    expected = 1.0 / np.sqrt(
        weights
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )

    assert actual.dtype == np.float64

    assert np.isfinite(actual).all()

    assert (actual > 0).all()

    np.testing.assert_array_equal(
        weights,
        before,
    )


@pytest.mark.parametrize(
    "factor",
    [0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0],
)
def test_modern_fixed_scale_weight_scaling(factor):

    weights = np.array(
        [0.25, 0.5, 1.0, 2.0, 4.0],
        dtype=np.float64,
    )

    actual = student_t_fixed_scale(
        factor * weights
    )

    expected = (
        student_t_fixed_scale(weights)
        / np.sqrt(factor)
    )

    assert_modern_array(
        actual,
        expected,
    )


# ==========================================================
# 2. Four-channel production mean and scale contracts
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    MODERN_CHANNELS,
)
@pytest.mark.parametrize(
    "gamma",
    [-0.5, 0.0, 0.37, 1.5],
)
@pytest.mark.parametrize(
    "sigma",
    [0.1, 0.75, 2.0],
)
def test_modern_channel_mean_and_scale(
    modern_evaluator,
    modern_population,
    channel,
    gamma,
    sigma,
):

    kind = modern_channel_kind(
        channel
    )

    population = modern_population

    mean, scale, _, _ = modern_evaluator(
        kind,
        population,
        gamma,
        sigma,
        MODERN_NU,
    )

    expected_mean = modern_reference_mean(
        kind,
        population["alpha"],
        population["car"],
        population["dy_a"],
        population["dy_b"],
        population["csy"],
        gamma,
        population["tenure"],
    )

    expected_scale = modern_reference_scale(
        sigma,
        population["weights"],
    )

    assert_modern_array(
        mean,
        expected_mean,
    )

    assert_modern_array(
        scale,
        expected_scale,
    )

    assert (scale > 0).all()


# ==========================================================
# 3. Full float64 density agreement
# ==========================================================


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "nu",
    MODERN_DEGREES_OF_FREEDOM,
)
@pytest.mark.parametrize(
    "sigma",
    [0.1, 0.75, 2.0],
)
def test_modern_float64_density_reference(
    modern_evaluator,
    mixed_modern_population,
    kind,
    nu,
    sigma,
):

    population = mixed_modern_population

    gamma = 0.37

    mean, scale, actual, total = modern_evaluator(
        kind,
        population,
        gamma,
        sigma,
        np.float64(nu),
    )

    expected_mean = modern_reference_mean(
        kind,
        population["alpha"],
        population["car"],
        population["dy_a"],
        population["dy_b"],
        population["csy"],
        gamma,
        population["tenure"],
    )

    expected_scale = modern_reference_scale(
        sigma,
        population["weights"],
    )

    scipy_reference = scipy_student_t.logpdf(
        population["y"],
        df=nu,
        loc=expected_mean,
        scale=expected_scale,
    )

    analytical_reference = modern_analytical_logpdf(
        population["y"],
        expected_mean,
        expected_scale,
        nu,
    )

    assert_modern_array(
        mean,
        expected_mean,
    )

    assert_modern_array(
        scale,
        expected_scale,
    )

    assert_modern_array(
        analytical_reference,
        scipy_reference,
    )

    assert_modern_array(
        actual,
        scipy_reference,
    )

    np.testing.assert_allclose(
        total,
        scipy_reference.sum(),
        atol=MODERN_TOTAL_ATOL,
        rtol=0,
    )


# ==========================================================
# 4. Original integer-nu production normalisation
# ==========================================================


def test_modern_production_offset_reference():

    offset = production_student_t_offset()

    np.testing.assert_allclose(
        offset,
        -5.61725332914875253e-10,
        atol=1e-15,
        rtol=0,
    )

    assert offset < 0


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "sigma",
    [0.05, 0.1, 0.5, 1.0, 2.0, 10.0],
)
def test_modern_production_integer_nu_density(
    modern_evaluator,
    modern_population,
    kind,
    sigma,
):

    population = modern_population

    gamma = 0.37

    mean, scale, actual, total = modern_evaluator(
        kind,
        population,
        gamma,
        sigma,
        MODERN_NU,
    )

    reference_mean = modern_reference_mean(
        kind,
        population["alpha"],
        population["car"],
        population["dy_a"],
        population["dy_b"],
        population["csy"],
        gamma,
        population["tenure"],
    )

    reference_scale = modern_reference_scale(
        sigma,
        population["weights"],
    )

    mathematical_reference = scipy_student_t.logpdf(
        population["y"],
        df=MODERN_NU,
        loc=reference_mean,
        scale=reference_scale,
    )

    offset = production_student_t_offset()

    production_reference = (
        mathematical_reference + offset
    )

    assert_modern_array(
        mean,
        reference_mean,
    )

    assert_modern_array(
        scale,
        reference_scale,
    )

    assert_modern_array(
        actual,
        production_reference,
    )

    np.testing.assert_allclose(
        total,
        production_reference.sum(),
        atol=MODERN_TOTAL_ATOL,
        rtol=0,
    )


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "sigma",
    [0.05, 0.5, 1.0, 10.0],
)
def test_modern_integer_float64_offset_identity(
    modern_evaluator,
    modern_population,
    kind,
    sigma,
):

    population = modern_population

    production = modern_evaluator(
        kind,
        population,
        0.37,
        sigma,
        MODERN_NU,
    )

    mathematical = modern_evaluator(
        kind,
        population,
        0.37,
        sigma,
        np.float64(MODERN_NU),
    )

    np.testing.assert_array_equal(
        production[0],
        mathematical[0],
    )

    np.testing.assert_array_equal(
        production[1],
        mathematical[1],
    )

    offset = production_student_t_offset()

    expected = np.full(
        len(population["y"]),
        offset,
        dtype=np.float64,
    )

    assert_modern_array(
        production[2] - mathematical[2],
        expected,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        production[3] - mathematical[3],
        len(population["y"]) * offset,
        atol=MODERN_TOTAL_ATOL,
        rtol=0,
    )


# ==========================================================
# 5. Zero-residual analytical reference
# ==========================================================


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "sigma",
    [0.05, 0.1, 0.5, 1.0, 2.0, 10.0],
)
def test_modern_zero_residual_density(
    modern_evaluator,
    small_modern_population,
    kind,
    sigma,
):

    population = copy_modern_population(
        small_modern_population
    )

    population["alpha"][:] = 0.0

    population["car"][:] = 0.0

    population["y"][:] = 0.0

    mean, scale, actual, _ = modern_evaluator(
        kind,
        population,
        0.0,
        sigma,
        MODERN_NU,
    )

    np.testing.assert_array_equal(
        mean,
        np.zeros_like(mean),
    )

    # At nu=4, the standard Student-t density
    # evaluated at its mean is exactly 3/8.

    expected = (
        np.log(3.0 / 8.0)
        - np.log(scale)
        + production_student_t_offset()
    )

    assert_modern_array(
        actual,
        expected,
    )


# ==========================================================
# 6. Teammate contrast invariance
# ==========================================================


@pytest.mark.parametrize(
    "shift",
    [-1000.0, -10.0, 0.0, 10.0, 1000.0],
)
def test_modern_contrast_common_driver_shift(
    modern_evaluator,
    mixed_modern_population,
    shift,
):

    population = mixed_modern_population

    baseline = modern_evaluator(
        "contrast",
        population,
        0.37,
        0.75,
        MODERN_NU,
    )

    shifted = copy_modern_population(
        population
    )

    shifted["alpha"] += shift

    actual = modern_evaluator(
        "contrast",
        shifted,
        0.37,
        0.75,
        MODERN_NU,
    )

    for a, b in zip(
        actual[:3],
        baseline[:3],
    ):

        assert_modern_array(a, b)

    np.testing.assert_allclose(
        actual[3],
        baseline[3],
        atol=MODERN_TOTAL_ATOL,
        rtol=0,
    )


@pytest.mark.parametrize(
    "magnitude",
    [-1e12, -1e6, 0.0, 1e6, 1e12],
)
def test_modern_contrast_constructor_independence(
    modern_evaluator,
    mixed_modern_population,
    magnitude,
):

    population = mixed_modern_population

    baseline = modern_evaluator(
        "contrast",
        population,
        0.37,
        0.75,
        MODERN_NU,
    )

    modified = copy_modern_population(
        population
    )

    modified["car"][:] = magnitude

    actual = modern_evaluator(
        "contrast",
        modified,
        0.37,
        0.75,
        MODERN_NU,
    )

    for a, b in zip(
        actual,
        baseline,
    ):

        np.testing.assert_array_equal(
            a,
            b,
        )


@pytest.mark.parametrize(
    "gamma",
    [-0.5, 0.0, 0.37, 1.5],
)
def test_modern_contrast_teammate_swap(
    modern_evaluator,
    mixed_modern_population,
    gamma,
):

    population = mixed_modern_population

    baseline = modern_evaluator(
        "contrast",
        population,
        gamma,
        0.75,
        MODERN_NU,
    )

    swapped = copy_modern_population(
        population
    )

    swapped["dy_a"] = population["dy_b"].copy()

    swapped["dy_b"] = population["dy_a"].copy()

    swapped["tenure"] *= -1.0

    swapped["y"] *= -1.0

    actual = modern_evaluator(
        "contrast",
        swapped,
        gamma,
        0.75,
        MODERN_NU,
    )

    assert_modern_array(
        actual[0],
        -baseline[0],
    )

    assert_modern_array(
        actual[1],
        baseline[1],
    )

    assert_modern_array(
        actual[2],
        baseline[2],
    )

    np.testing.assert_allclose(
        actual[3],
        baseline[3],
        atol=MODERN_TOTAL_ATOL,
        rtol=0,
    )


# ==========================================================
# 7. Teammate level invariance
# ==========================================================


@pytest.mark.parametrize(
    "gamma",
    [-0.5, 0.0, 0.37, 1.5],
)
def test_modern_level_teammate_swap(
    modern_evaluator,
    mixed_modern_population,
    gamma,
):

    population = mixed_modern_population

    baseline = modern_evaluator(
        "level",
        population,
        gamma,
        0.75,
        MODERN_NU,
    )

    swapped = copy_modern_population(
        population
    )

    swapped["dy_a"] = population["dy_b"].copy()

    swapped["dy_b"] = population["dy_a"].copy()

    actual = modern_evaluator(
        "level",
        swapped,
        gamma,
        0.75,
        MODERN_NU,
    )

    for a, b in zip(
        actual,
        baseline,
    ):

        np.testing.assert_array_equal(
            a,
            b,
        )


@pytest.mark.parametrize(
    "shift",
    [-1000.0, -10.0, 0.0, 10.0, 1000.0],
)
def test_modern_level_driver_car_compensation(
    modern_evaluator,
    mixed_modern_population,
    shift,
):

    population = mixed_modern_population

    baseline = modern_evaluator(
        "level",
        population,
        0.37,
        0.75,
        MODERN_NU,
    )

    modified = copy_modern_population(
        population
    )

    modified["alpha"] += shift

    modified["car"] -= shift

    actual = modern_evaluator(
        "level",
        modified,
        0.37,
        0.75,
        MODERN_NU,
    )

    for a, b in zip(
        actual[:3],
        baseline[:3],
    ):

        assert_modern_array(a, b)

    np.testing.assert_allclose(
        actual[3],
        baseline[3],
        atol=MODERN_TOTAL_ATOL,
        rtol=0,
    )


# ==========================================================
# 8. Familiarity contribution
# ==========================================================


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "gamma",
    [-2.0, -0.5, 0.0, 0.37, 2.0],
)
def test_modern_isolated_familiarity_effect(
    modern_evaluator,
    small_modern_population,
    kind,
    gamma,
):

    population = copy_modern_population(
        small_modern_population
    )

    population["alpha"][:] = 0.0

    population["car"][:] = 0.0

    mean, _, _, _ = modern_evaluator(
        kind,
        population,
        gamma,
        0.75,
        MODERN_NU,
    )

    expected = gamma * population["tenure"]

    assert_modern_array(
        mean,
        expected,
    )


# ==========================================================
# 9. Weighting semantics
# ==========================================================


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
def test_modern_weights_modify_scale_not_logpdf(
    modern_evaluator,
    small_modern_population,
    kind,
):

    population = copy_modern_population(
        small_modern_population
    )

    population["alpha"][:] = 0.0

    population["car"][:] = 0.0

    population["weights"][:] = np.array(
        [0.25, 0.5, 0.75, 1.0,
         1.25, 1.5, 2.0, 4.0]
    )

    population["y"][:] = np.linspace(
        -2.0,
        2.0,
        8,
    )

    sigma = 0.75

    mean, scale, actual, _ = modern_evaluator(
        kind,
        population,
        0.0,
        sigma,
        MODERN_NU,
    )

    offset = production_student_t_offset()

    scale_weighted = scipy_student_t.logpdf(
        population["y"],
        df=MODERN_NU,
        loc=mean,
        scale=sigma / np.sqrt(
            population["weights"]
        ),
    ) + offset

    power_weighted = population["weights"] * (
        scipy_student_t.logpdf(
            population["y"],
            df=MODERN_NU,
            loc=mean,
            scale=sigma,
        ) + offset
    )

    assert_modern_array(
        actual,
        scale_weighted,
    )

    assert_modern_array(
        scale,
        sigma / np.sqrt(
            population["weights"]
        ),
    )

    assert not np.allclose(
        actual,
        power_weighted,
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "factor",
    [0.01, 0.1, 0.5, 2.0, 10.0, 100.0],
)
def test_modern_weight_sigma_compensation(
    modern_evaluator,
    small_modern_population,
    kind,
    factor,
):

    population = small_modern_population

    baseline = modern_evaluator(
        kind,
        population,
        0.37,
        0.75,
        MODERN_NU,
    )

    modified = copy_modern_population(
        population
    )

    modified["weights"] *= factor

    actual = modern_evaluator(
        kind,
        modified,
        0.37,
        0.75 * np.sqrt(factor),
        MODERN_NU,
    )

    for a, b in zip(
        actual[:3],
        baseline[:3],
    ):

        assert_modern_array(a, b)

    np.testing.assert_allclose(
        actual[3],
        baseline[3],
        atol=MODERN_TOTAL_ATOL,
        rtol=0,
    )


# ==========================================================
# 10. Unused latent states
# ==========================================================


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "magnitude",
    [-1e12, -1e6, 0.0, 1e6, 1e12],
)
def test_modern_unused_states(
    modern_evaluator,
    mixed_modern_population,
    kind,
    magnitude,
):

    population = mixed_modern_population

    baseline = modern_evaluator(
        kind,
        population,
        0.37,
        0.75,
        MODERN_NU,
    )

    modified = copy_modern_population(
        population
    )

    modified["alpha"] = np.append(
        modified["alpha"],
        [magnitude, -magnitude],
    )

    modified["car"] = np.append(
        modified["car"],
        [magnitude, -magnitude],
    )

    actual = modern_evaluator(
        kind,
        modified,
        0.37,
        0.75,
        MODERN_NU,
    )

    for a, b in zip(
        actual,
        baseline,
    ):

        np.testing.assert_array_equal(
            a,
            b,
        )


# ==========================================================
# 11. Random parameter reference tests
# ==========================================================


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "seed",
    range(10),
)
def test_modern_random_parameters(
    modern_evaluator,
    mixed_modern_population,
    kind,
    seed,
):

    rng = np.random.default_rng(seed)

    for _ in range(10):

        population = copy_modern_population(
            mixed_modern_population
        )

        population["alpha"][:] = rng.normal(
            size=len(population["alpha"])
        )

        population["car"][:] = rng.normal(
            size=len(population["car"])
        )

        population["y"][:] = rng.normal(
            size=len(population["y"])
        )

        gamma = float(
            rng.normal()
        )

        sigma = float(
            np.exp(
                rng.uniform(-3.0, 3.0)
            )
        )

        mean, scale, actual, total = modern_evaluator(
            kind,
            population,
            gamma,
            sigma,
            MODERN_NU,
        )

        expected_mean = modern_reference_mean(
            kind,
            population["alpha"],
            population["car"],
            population["dy_a"],
            population["dy_b"],
            population["csy"],
            gamma,
            population["tenure"],
        )

        expected_scale = modern_reference_scale(
            sigma,
            population["weights"],
        )

        expected = scipy_student_t.logpdf(
            population["y"],
            df=MODERN_NU,
            loc=expected_mean,
            scale=expected_scale,
        ) + production_student_t_offset()

        assert_modern_array(
            mean,
            expected_mean,
        )

        assert_modern_array(
            scale,
            expected_scale,
        )

        assert_modern_array(
            actual,
            expected,
        )

        np.testing.assert_allclose(
            total,
            expected.sum(),
            atol=MODERN_TOTAL_ATOL,
            rtol=0,
        )


# ==========================================================
# 12. Numerical stress tests
# ==========================================================


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
@pytest.mark.parametrize(
    "latent_scale",
    [1e-6, 1.0, 1e6],
)
@pytest.mark.parametrize(
    "sigma",
    [1e-6, 1.0, 1e6],
)
def test_modern_extreme_valid_parameters(
    modern_evaluator,
    small_modern_population,
    kind,
    latent_scale,
    sigma,
):

    population = copy_modern_population(
        small_modern_population
    )

    population["alpha"] *= latent_scale

    population["car"] *= latent_scale

    population["weights"][:] = np.geomspace(
        1e-12,
        1e12,
        len(population["weights"]),
    )

    gamma = 0.37 * latent_scale

    mean, scale, actual, total = modern_evaluator(
        kind,
        population,
        gamma,
        sigma,
        MODERN_NU,
    )

    expected_mean = modern_reference_mean(
        kind,
        population["alpha"],
        population["car"],
        population["dy_a"],
        population["dy_b"],
        population["csy"],
        gamma,
        population["tenure"],
    )

    expected_scale = modern_reference_scale(
        sigma,
        population["weights"],
    )

    expected = scipy_student_t.logpdf(
        population["y"],
        df=MODERN_NU,
        loc=expected_mean,
        scale=expected_scale,
    ) + production_student_t_offset()

    assert_modern_array(
        mean,
        expected_mean,
        atol=1e-8,
        rtol=1e-12,
    )

    assert_modern_array(
        scale,
        expected_scale,
        atol=1e-10,
        rtol=1e-12,
    )

    assert_modern_array(
        actual,
        expected,
        atol=1e-8,
        rtol=1e-10,
    )

    np.testing.assert_allclose(
        total,
        expected.sum(),
        atol=MODERN_TOTAL_ATOL,
        rtol=1e-10,
    )


# ==========================================================
# 13. Input protection and repeatability
# ==========================================================


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
def test_modern_likelihood_does_not_mutate_inputs(
    modern_evaluator,
    mixed_modern_population,
    kind,
):

    population = mixed_modern_population

    before = copy_modern_population(
        population
    )

    modern_evaluator(
        kind,
        population,
        0.37,
        0.75,
        MODERN_NU,
    )

    assert_modern_population_unchanged(
        population,
        before,
    )


@pytest.mark.parametrize(
    "kind",
    ["contrast", "level"],
)
def test_modern_likelihood_repeatability(
    modern_evaluator,
    mixed_modern_population,
    kind,
):

    population = mixed_modern_population

    baseline = modern_evaluator(
        kind,
        population,
        0.37,
        0.75,
        MODERN_NU,
    )

    for _ in range(10):

        actual = modern_evaluator(
            kind,
            population,
            0.37,
            0.75,
            MODERN_NU,
        )

        for a, b in zip(
            actual,
            baseline,
        ):

            np.testing.assert_array_equal(
                a,
                b,
            )
