"""Gradient tests for the Pantheon likelihood expressions.

Independent analytical derivatives and finite differences are
used to validate symbolic likelihood gradients.

No local benchmarks, network access, joint model construction
or posterior sampling are required.
"""

import numpy as np
import pytest
import pytensor
import pytensor.tensor as pt

from scipy.special import logsumexp

from pantheon.model.likelihoods import (
    plackett_luce_logp_vectorized,
)


# ==========================================================
# Historical gradient acceptance tolerances
# ==========================================================


HIST_VALUE_ATOL = 1e-10

HIST_GRAD_ATOL = 1e-9

HIST_FD_ATOL = 1e-7

HIST_FD_RTOL = 1e-6

HIST_FD_STEP = 1e-4

HIST_STRESS_VALUE_ATOL = 1e-8

HIST_STRESS_GRAD_ATOL = 1e-7

HIST_STRESS_RTOL = 1e-8


# ==========================================================
# Independent synthetic ranking construction
# ==========================================================


def make_gradient_ranking_pack(races, *, padding=0):

    n_races = len(races)

    max_field = max(
        len(race) for race in races
    ) + padding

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
                k >= j
                for k in range(max_field)
            ]
            for j in range(max_field)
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
    }


def make_gradient_population(
    field_sizes,
    *,
    seed=42,
    n_drivers=32,
    n_constructors=12,
):

    rng = np.random.default_rng(seed)

    races = []

    for field_size in field_sizes:

        drivers = rng.choice(
            n_drivers,
            size=field_size,
            replace=False,
        )

        constructors = rng.integers(
            0,
            n_constructors,
            size=field_size,
        )

        familiarity = rng.normal(
            size=field_size,
        )

        races.append(
            [
                (int(d), int(c), float(t))
                for d, c, t in zip(
                    drivers,
                    constructors,
                    familiarity,
                )
            ]
        )

    alpha = rng.normal(
        size=n_drivers,
    ).astype(np.float64)

    car = rng.normal(
        size=n_constructors,
    ).astype(np.float64)

    return races, alpha, car


# ==========================================================
# Independent analytical historical reference
# ==========================================================


def analytical_historical_gradient(
    races,
    alpha,
    car,
    gamma,
    temperature,
):
    """Sequential Plackett-Luce value and analytical derivatives.

    The reference does not use the production masks,
    symbolic differentiation or vectorised likelihood.
    """

    alpha = np.asarray(alpha, dtype=np.float64)

    car = np.asarray(car, dtype=np.float64)

    value = 0.0

    grad_alpha = np.zeros_like(alpha)

    grad_car = np.zeros_like(car)

    grad_gamma = 0.0

    grad_temperature = 0.0

    for race in races:

        scores = np.array(
            [
                alpha[d] + car[c] + gamma * t
                for d, c, t in race
            ],
            dtype=np.float64,
        )

        scaled = scores / temperature

        for j in range(len(race) - 1):

            remaining = scaled[j:]

            log_denom = logsumexp(remaining)

            probabilities = np.exp(
                remaining - log_denom
            )

            value += scaled[j] - log_denom

            coefficients = -probabilities.copy()

            coefficients[0] += 1.0

            score_gradients = (
                coefficients / temperature
            )

            for k, coefficient in enumerate(
                score_gradients,
                start=j,
            ):

                d, c, t = race[k]

                grad_alpha[d] += coefficient

                grad_car[c] += coefficient

                grad_gamma += coefficient * t

            grad_temperature -= np.dot(
                coefficients,
                scores[j:],
            ) / temperature ** 2

    return (
        np.float64(value),
        grad_alpha,
        grad_car,
        np.float64(grad_gamma),
        np.float64(grad_temperature),
    )


# ==========================================================
# Symbolic historical gradient evaluator
# ==========================================================


@pytest.fixture(scope="module")
def historical_gradient_evaluator():

    cache = {}

    def evaluate(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    ):

        signature = tuple(
            (
                key,
                array.shape,
                array.dtype.str,
                array.tobytes(),
            )
            for key, array in pack.items()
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

            inputs = [
                alpha_symbol,
                car_symbol,
                gamma_symbol,
                temperature_symbol,
            ]

            value = plackett_luce_logp_vectorized(
                pack,
                *inputs,
            )

            gradients = pt.grad(
                value,
                inputs,
            )

            outputs = [
                value,
                *gradients,
            ]

            assert all(
                output.dtype == "float64"
                for output in outputs
            )

            cache[signature] = pytensor.function(
                inputs,
                outputs,
            )

        return cache[signature](
            np.asarray(alpha, dtype=np.float64),
            np.asarray(car, dtype=np.float64),
            np.float64(gamma),
            np.float64(temperature),
        )

    yield evaluate

    cache.clear()


def assert_historical_gradient_result(
    actual,
    expected,
    *,
    value_atol=HIST_VALUE_ATOL,
    gradient_atol=HIST_GRAD_ATOL,
    rtol=0.0,
):

    assert len(actual) == len(expected) == 5

    for i, (observed, reference) in enumerate(
        zip(actual, expected)
    ):

        observed = np.asarray(observed)

        reference = np.asarray(reference)

        assert observed.shape == reference.shape

        assert observed.dtype == np.float64

        assert np.isfinite(observed).all()

        np.testing.assert_allclose(
            observed,
            reference,
            atol=(
                value_atol
                if i == 0
                else gradient_atol
            ),
            rtol=rtol,
            err_msg=(
                "Historical output family "
                f"{i}"
            ),
        )


@pytest.fixture(scope="module")
def binary_gradient_population():

    races = [
        [
            (0, 0, 0.5),
            (1, 1, -0.5),
        ]
    ]

    return races, make_gradient_ranking_pack(races)


@pytest.fixture(scope="module")
def mixed_gradient_population():

    races, alpha, car = make_gradient_population(
        (2, 5, 8, 14),
        seed=42,
    )

    return (
        races,
        make_gradient_ranking_pack(races),
        alpha,
        car,
    )


# ==========================================================
# 1. Binary analytical gradient
# ==========================================================


@pytest.mark.parametrize(
    "difference",
    [-20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0],
)
@pytest.mark.parametrize(
    "temperature",
    [0.1, 0.5, 1.0, 1.5, 2.0, 10.0],
)
def test_historical_gradient_binary_closed_form(
    historical_gradient_evaluator,
    binary_gradient_population,
    difference,
    temperature,
):

    _, pack = binary_gradient_population

    alpha = np.array(
        [difference, 0.0],
        dtype=np.float64,
    )

    car = np.zeros(2)

    gamma = 0.0

    actual = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    )

    z = difference / temperature

    value = -np.logaddexp(
        0.0,
        -z,
    )

    q = np.exp(
        -np.logaddexp(0.0, z)
    )

    coefficient = q / temperature

    expected = (
        value,
        np.array(
            [coefficient, -coefficient]
        ),
        np.array(
            [coefficient, -coefficient]
        ),
        coefficient,
        -q * difference / temperature ** 2,
    )

    assert_historical_gradient_result(
        actual,
        expected,
    )


# ==========================================================
# 2. Equal-strength analytical gradients
# ==========================================================


@pytest.mark.parametrize(
    "field_size",
    [2, 3, 4, 8, 14, 20, 28],
)
@pytest.mark.parametrize(
    "temperature",
    [0.1, 1.0, 10.0],
)
def test_historical_gradient_equal_strength(
    historical_gradient_evaluator,
    field_size,
    temperature,
):

    races = [
        [
            (d, 0, 0.0)
            for d in range(field_size)
        ]
    ]

    pack = make_gradient_ranking_pack(races)

    alpha = np.zeros(field_size)

    car = np.zeros(1)

    actual = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.0,
        temperature,
    )

    expected_alpha = np.zeros(field_size)

    for j in range(field_size - 1):

        expected_alpha[j] += 1.0 / temperature

        expected_alpha[j:] -= (
            1.0
            / (temperature * (field_size - j))
        )

    expected = analytical_historical_gradient(
        races,
        alpha,
        car,
        0.0,
        temperature,
    )

    assert_historical_gradient_result(
        actual,
        expected,
    )

    np.testing.assert_allclose(
        actual[1],
        expected_alpha,
        atol=HIST_GRAD_ATOL,
        rtol=0,
    )

    np.testing.assert_allclose(
        actual[2],
        np.zeros(1),
        atol=HIST_GRAD_ATOL,
        rtol=0,
    )

    assert actual[3] == 0.0

    assert actual[4] == 0.0


# ==========================================================
# 3. Mixed fields and shared latent states
# ==========================================================


@pytest.mark.parametrize(
    "field_sizes",
    [
        (2,),
        (3,),
        (8,),
        (28,),
        (2, 3, 8),
        (8, 3, 2),
        (14, 20, 28),
        (4, 4, 4),
        (2, 28, 3, 14, 8),
        (2,) * 20,
    ],
)
@pytest.mark.parametrize(
    "temperature",
    [0.1, 0.5, 1.5, 10.0],
)
def test_historical_gradient_mixed_fields(
    historical_gradient_evaluator,
    field_sizes,
    temperature,
):

    races, alpha, car = make_gradient_population(
        field_sizes,
        seed=42,
    )

    pack = make_gradient_ranking_pack(races)

    actual = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.37,
        temperature,
    )

    expected = analytical_historical_gradient(
        races,
        alpha,
        car,
        0.37,
        temperature,
    )

    assert_historical_gradient_result(
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "seed",
    range(10),
)
def test_historical_gradient_random_parameters(
    historical_gradient_evaluator,
    mixed_gradient_population,
    seed,
):

    races, pack, alpha, car = mixed_gradient_population

    rng = np.random.default_rng(seed)

    for _ in range(10):

        a = rng.normal(size=len(alpha))

        c = rng.normal(size=len(car))

        gamma = float(rng.normal())

        temperature = float(
            np.exp(
                rng.uniform(-2.0, 2.0)
            )
        )

        actual = historical_gradient_evaluator(
            pack,
            a,
            c,
            gamma,
            temperature,
        )

        expected = analytical_historical_gradient(
            races,
            a,
            c,
            gamma,
            temperature,
        )

        assert_historical_gradient_result(
            actual,
            expected,
        )


# ==========================================================
# 4. Gradient invariance identities
# ==========================================================


@pytest.mark.parametrize(
    "gamma",
    [-1.0, 0.0, 0.37, 2.0],
)
@pytest.mark.parametrize(
    "temperature",
    [0.1, 0.5, 1.5, 10.0],
)
def test_historical_gradient_translation_identity(
    historical_gradient_evaluator,
    mixed_gradient_population,
    gamma,
    temperature,
):

    _, pack, alpha, car = mixed_gradient_population

    _, ga, gc, _, _ = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    )

    np.testing.assert_allclose(
        ga.sum(),
        0.0,
        atol=HIST_GRAD_ATOL,
        rtol=0,
    )

    np.testing.assert_allclose(
        gc.sum(),
        0.0,
        atol=HIST_GRAD_ATOL,
        rtol=0,
    )


@pytest.mark.parametrize(
    "gamma",
    [-1.0, 0.0, 0.37, 2.0],
)
@pytest.mark.parametrize(
    "temperature",
    [0.1, 0.5, 1.5, 10.0],
)
def test_historical_gradient_joint_scale_identity(
    historical_gradient_evaluator,
    mixed_gradient_population,
    gamma,
    temperature,
):

    _, pack, alpha, car = mixed_gradient_population

    _, ga, gc, gg, gt = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    )

    identity = (
        np.dot(alpha, ga)
        + np.dot(car, gc)
        + gamma * gg
        + temperature * gt
    )

    np.testing.assert_allclose(
        identity,
        0.0,
        atol=HIST_GRAD_ATOL,
        rtol=0,
    )


@pytest.mark.parametrize(
    "factor",
    [0.01, 0.1, 0.5, 2.0, 10.0, 100.0],
)
def test_historical_gradient_joint_scale_covariance(
    historical_gradient_evaluator,
    mixed_gradient_population,
    factor,
):

    _, pack, alpha, car = mixed_gradient_population

    baseline = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.37,
        1.5,
    )

    actual = historical_gradient_evaluator(
        pack,
        factor * alpha,
        factor * car,
        factor * 0.37,
        factor * 1.5,
    )

    expected = (
        baseline[0],
        *[
            gradient / factor
            for gradient in baseline[1:]
        ],
    )

    assert_historical_gradient_result(
        actual,
        expected,
    )


# ==========================================================
# 5. Race additivity
# ==========================================================


@pytest.mark.parametrize(
    "temperature",
    [0.1, 0.5, 1.5, 10.0],
)
def test_historical_gradient_race_additivity(
    historical_gradient_evaluator,
    mixed_gradient_population,
    temperature,
):

    races, pack, alpha, car = mixed_gradient_population

    actual = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.37,
        temperature,
    )

    separate = [
        historical_gradient_evaluator(
            make_gradient_ranking_pack([race]),
            alpha,
            car,
            0.37,
            temperature,
        )
        for race in races
    ]

    expected = tuple(
        np.sum(
            np.stack(family),
            axis=0,
        )
        for family in zip(*separate)
    )

    assert_historical_gradient_result(
        actual,
        expected,
    )


# ==========================================================
# 6. Unused-state and padding isolation
# ==========================================================


@pytest.mark.parametrize(
    "magnitude",
    [-1e12, -1e6, 0.0, 1e6, 1e12],
)
def test_historical_gradient_unused_states_exact_zero(
    historical_gradient_evaluator,
    mixed_gradient_population,
    magnitude,
):

    _, pack, alpha, car = mixed_gradient_population

    baseline = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.37,
        1.5,
    )

    actual = historical_gradient_evaluator(
        pack,
        np.append(alpha, [magnitude, -magnitude]),
        np.append(car, [magnitude, -magnitude]),
        0.37,
        1.5,
    )

    np.testing.assert_array_equal(
        actual[1][-2:],
        np.zeros(2),
    )

    np.testing.assert_array_equal(
        actual[2][-2:],
        np.zeros(2),
    )

    reduced = (
        actual[0],
        actual[1][:-2],
        actual[2][:-2],
        actual[3],
        actual[4],
    )

    assert_historical_gradient_result(
        reduced,
        baseline,
    )


@pytest.mark.parametrize(
    "magnitude",
    [-1e12, -1e6, 0.0, 1e6, 1e12],
)
def test_historical_gradient_padding_states_exact_zero(
    historical_gradient_evaluator,
    mixed_gradient_population,
    magnitude,
):

    races, pack, alpha, car = mixed_gradient_population

    baseline = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.37,
        1.5,
    )

    padded = make_gradient_ranking_pack(
        races,
        padding=5,
    )

    invalid = ~padded["valid"]

    padded["dy"][invalid] = len(alpha)

    padded["csy"][invalid] = len(car)

    padded["tenure"][invalid] = magnitude

    actual = historical_gradient_evaluator(
        padded,
        np.append(alpha, magnitude),
        np.append(car, magnitude),
        0.37,
        1.5,
    )

    assert actual[1][-1] == 0.0

    assert actual[2][-1] == 0.0

    reduced = (
        actual[0],
        actual[1][:-1],
        actual[2][:-1],
        actual[3],
        actual[4],
    )

    assert_historical_gradient_result(
        reduced,
        baseline,
    )


def test_historical_gradient_unobserved_internal_states(
    historical_gradient_evaluator,
):

    races = [
        [
            (0, 1, 0.3),
            (3, 4, -0.3),
        ],
        [
            (3, 1, 0.5),
            (5, 4, -0.5),
        ],
    ]

    pack = make_gradient_ranking_pack(races)

    alpha = np.linspace(-1.0, 1.0, 8)

    car = np.linspace(-0.5, 0.5, 6)

    actual = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.37,
        1.5,
    )

    np.testing.assert_array_equal(
        actual[1][[1, 2, 4, 6, 7]],
        np.zeros(5),
    )

    np.testing.assert_array_equal(
        actual[2][[0, 2, 3, 5]],
        np.zeros(4),
    )

    expected = analytical_historical_gradient(
        races,
        alpha,
        car,
        0.37,
        1.5,
    )

    assert_historical_gradient_result(
        actual,
        expected,
    )


# ==========================================================
# 7. Independent finite differences
# ==========================================================


def independent_historical_value(
    races,
    alpha,
    car,
    gamma,
    temperature,
):

    result = 0.0

    for race in races:

        scores = np.array(
            [
                (
                    alpha[d]
                    + car[c]
                    + gamma * t
                ) / temperature
                for d, c, t in race
            ],
            dtype=np.float64,
        )

        for j in range(len(scores) - 1):

            result += (
                scores[j]
                - logsumexp(scores[j:])
            )

    return float(result)


def historical_finite_difference(
    races,
    alpha,
    car,
    gamma,
    temperature,
):
    """Fourth-order central finite differences.

    Use an independent scalar value implementation,
    not symbolic gradients or the analytical derivative.
    """

    n_alpha = len(alpha)

    n_car = len(car)

    x = np.concatenate(
        [
            alpha,
            car,
            [gamma, temperature],
        ]
    ).astype(np.float64)

    def evaluate(vector):

        return independent_historical_value(
            races,
            vector[:n_alpha],
            vector[n_alpha:n_alpha + n_car],
            vector[-2],
            vector[-1],
        )

    gradient = np.zeros_like(x)

    for i in range(len(x)):

        h = HIST_FD_STEP * max(
            1.0,
            abs(x[i]),
        )

        if i == len(x) - 1:

            h = min(
                h,
                temperature / 10.0,
            )

        xp2 = x.copy()

        xp1 = x.copy()

        xm1 = x.copy()

        xm2 = x.copy()

        xp2[i] += 2.0 * h

        xp1[i] += h

        xm1[i] -= h

        xm2[i] -= 2.0 * h

        gradient[i] = (
            -evaluate(xp2)
            + 8.0 * evaluate(xp1)
            - 8.0 * evaluate(xm1)
            + evaluate(xm2)
        ) / (12.0 * h)

    return (
        gradient[:n_alpha],
        gradient[n_alpha:n_alpha + n_car],
        gradient[-2],
        gradient[-1],
    )


@pytest.mark.parametrize(
    "seed",
    range(5),
)
@pytest.mark.parametrize(
    "temperature",
    [0.5, 1.5, 3.0],
)
def test_historical_gradient_finite_difference(
    historical_gradient_evaluator,
    mixed_gradient_population,
    seed,
    temperature,
):

    races, pack, alpha, car = mixed_gradient_population

    rng = np.random.default_rng(seed)

    a = rng.normal(size=len(alpha))

    c = rng.normal(size=len(car))

    gamma = float(rng.normal())

    actual = historical_gradient_evaluator(
        pack,
        a,
        c,
        gamma,
        temperature,
    )

    expected = historical_finite_difference(
        races,
        a,
        c,
        gamma,
        temperature,
    )

    for observed, reference in zip(
        actual[1:],
        expected,
    ):

        np.testing.assert_allclose(
            observed,
            reference,
            atol=HIST_FD_ATOL,
            rtol=HIST_FD_RTOL,
        )


# ==========================================================
# 8. Numerical stress tests
# ==========================================================


@pytest.mark.parametrize(
    "difference",
    [-1e6, -1e4, 1e4, 1e6],
)
@pytest.mark.parametrize(
    "temperature",
    [0.01, 0.1, 1.0, 10.0, 100.0],
)
def test_historical_gradient_extreme_binary(
    historical_gradient_evaluator,
    binary_gradient_population,
    difference,
    temperature,
):

    races, pack = binary_gradient_population

    alpha = np.array(
        [difference, 0.0]
    )

    car = np.zeros(2)

    actual = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.0,
        temperature,
    )

    expected = analytical_historical_gradient(
        races,
        alpha,
        car,
        0.0,
        temperature,
    )

    assert_historical_gradient_result(
        actual,
        expected,
        value_atol=HIST_STRESS_VALUE_ATOL,
        gradient_atol=HIST_STRESS_GRAD_ATOL,
        rtol=HIST_STRESS_RTOL,
    )


@pytest.mark.parametrize(
    "scale",
    [100.0, 10000.0],
)
@pytest.mark.parametrize(
    "temperature",
    [0.01, 1.0, 100.0],
)
def test_historical_gradient_extreme_mixed_fields(
    historical_gradient_evaluator,
    mixed_gradient_population,
    scale,
    temperature,
):

    races, pack, alpha, car = mixed_gradient_population

    alpha = scale * alpha

    car = scale * car

    gamma = scale * 0.37

    actual = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        gamma,
        temperature,
    )

    expected = analytical_historical_gradient(
        races,
        alpha,
        car,
        gamma,
        temperature,
    )

    assert_historical_gradient_result(
        actual,
        expected,
        value_atol=HIST_STRESS_VALUE_ATOL,
        gradient_atol=HIST_STRESS_GRAD_ATOL,
        rtol=HIST_STRESS_RTOL,
    )


# ==========================================================
# 9. Input protection and repeatability
# ==========================================================


def test_historical_gradient_inputs_unchanged(
    historical_gradient_evaluator,
    mixed_gradient_population,
):

    _, pack, alpha, car = mixed_gradient_population

    pack_before = {
        key: value.copy()
        for key, value in pack.items()
    }

    alpha_before = alpha.copy()

    car_before = car.copy()

    historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.37,
        1.5,
    )

    for key in pack:

        np.testing.assert_array_equal(
            pack[key],
            pack_before[key],
        )

    np.testing.assert_array_equal(
        alpha,
        alpha_before,
    )

    np.testing.assert_array_equal(
        car,
        car_before,
    )


def test_historical_gradient_repeatability(
    historical_gradient_evaluator,
    mixed_gradient_population,
):

    _, pack, alpha, car = mixed_gradient_population

    baseline = historical_gradient_evaluator(
        pack,
        alpha,
        car,
        0.37,
        1.5,
    )

    for _ in range(10):

        actual = historical_gradient_evaluator(
            pack,
            alpha,
            car,
            0.37,
            1.5,
        )

        for observed, reference in zip(
            actual,
            baseline,
        ):

            np.testing.assert_array_equal(
                observed,
                reference,
            )



# ==========================================================
# Modern Student-t likelihood gradient tests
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


MODERN_VALUE_ATOL = 1e-10

MODERN_GRAD_ATOL = 1e-9

MODERN_FD_ATOL = 1e-7

MODERN_FD_RTOL = 1e-6

MODERN_FD_STEP = 1e-4

MODERN_STRESS_VALUE_ATOL = 1e-8

MODERN_STRESS_GRAD_ATOL = 1e-7

MODERN_STRESS_RTOL = 1e-8


MODERN_CHANNELS = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)


# ==========================================================
# Independent synthetic observation construction
# ==========================================================


def make_modern_gradient_population(
    channel,
    n_rows,
    *,
    seed=42,
    n_drivers=12,
    n_constructors=6,
):

    rng = np.random.default_rng(seed)

    dy_a = rng.integers(
        0,
        n_drivers - 2,
        size=n_rows,
        dtype=np.int64,
    )

    dy_b = rng.integers(
        0,
        n_drivers - 3,
        size=n_rows,
        dtype=np.int64,
    )

    dy_b += (dy_b >= dy_a).astype(np.int64)

    csy = rng.integers(
        0,
        n_constructors - 2,
        size=n_rows,
        dtype=np.int64,
    )

    if channel.startswith("pace"):

        weights = rng.uniform(
            0.6,
            1.4,
            size=n_rows,
        )

    elif channel == "q_contrast":

        weights = rng.choice(
            [1.0 / 3.0, 0.5, 1.0],
            size=n_rows,
        )

    elif channel == "q1_level":

        weights = np.ones(n_rows)

    else:

        raise ValueError(
            f"Unknown channel: {channel}"
        )

    return {
        "kind": (
            "contrast"
            if channel.endswith("contrast")
            else "level"
        ),
        "dy_a": dy_a,
        "dy_b": dy_b,
        "csy": csy,
        "tenure": rng.normal(
            size=n_rows,
        ).astype(np.float64),
        "weight": np.asarray(
            weights,
            dtype=np.float64,
        ),
        "y": rng.normal(
            size=n_rows,
        ).astype(np.float64),
        "alpha": rng.normal(
            size=n_drivers,
        ).astype(np.float64),
        "car": rng.normal(
            size=n_constructors,
        ).astype(np.float64),
    }


def copy_modern_gradient_population(data):

    return {
        key: (
            value.copy()
            if isinstance(value, np.ndarray)
            else value
        )
        for key, value in data.items()
    }


@pytest.fixture(scope="module")
def modern_gradient_populations():

    return {
        (channel, n_rows):
            make_modern_gradient_population(
                channel,
                n_rows,
                seed=42,
            )
        for channel in MODERN_CHANNELS
        for n_rows in (1, 8, 64, 1024)
    }


# ==========================================================
# Independent mathematical value and gradient references
# ==========================================================


def modern_reference_mean(
    data,
    alpha,
    car,
    gamma,
):

    a = alpha[data["dy_a"]]

    b = alpha[data["dy_b"]]

    if data["kind"] == "contrast":

        return a - b + gamma * data["tenure"]

    return (
        (a + b) / 2.0
        + car[data["csy"]]
        + gamma * data["tenure"]
    )


def modern_integer_nu_offset(nu=4):

    nu = float(nu)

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


def independent_modern_value(
    data,
    alpha,
    car,
    gamma,
    sigma,
    *,
    nu=4.0,
):

    mean = modern_reference_mean(
        data,
        alpha,
        car,
        gamma,
    )

    scale = sigma / np.sqrt(
        data["weight"]
    )

    return float(
        np.sum(
            scipy_student_t.logpdf(
                data["y"],
                df=nu,
                loc=mean,
                scale=scale,
            )
        )
    )


def analytical_modern_gradient(
    data,
    alpha,
    car,
    gamma,
    sigma,
    *,
    nu=4.0,
    production_integer_nu=False,
):

    mean = modern_reference_mean(
        data,
        alpha,
        car,
        gamma,
    )

    scale = sigma / np.sqrt(
        data["weight"]
    )

    residual = data["y"] - mean

    denominator = (
        nu * scale ** 2
        + residual ** 2
    )

    mean_gradient = (
        (nu + 1.0)
        * residual
        / denominator
    )

    sigma_gradient = np.sum(
        (
            -1.0
            + (
                (nu + 1.0)
                * residual ** 2
                / denominator
            )
        ) / sigma
    )

    alpha_gradient = np.zeros_like(alpha)

    car_gradient = np.zeros_like(car)

    # Explicit accumulation protects shared latent states.
    for i, contribution in enumerate(mean_gradient):

        a = data["dy_a"][i]

        b = data["dy_b"][i]

        if data["kind"] == "contrast":

            alpha_gradient[a] += contribution

            alpha_gradient[b] -= contribution

        else:

            alpha_gradient[a] += 0.5 * contribution

            alpha_gradient[b] += 0.5 * contribution

            car_gradient[data["csy"][i]] += contribution

    gamma_gradient = np.dot(
        mean_gradient,
        data["tenure"],
    )

    value = independent_modern_value(
        data,
        alpha,
        car,
        gamma,
        sigma,
        nu=nu,
    )

    if production_integer_nu:

        value += (
            len(data["y"])
            * modern_integer_nu_offset(nu)
        )

    return (
        np.float64(value),
        alpha_gradient,
        car_gradient,
        np.float64(gamma_gradient),
        np.float64(sigma_gradient),
    )


# ==========================================================
# Symbolic gradient evaluator
# ==========================================================


@pytest.fixture(scope="module")
def modern_gradient_evaluator():

    cache = {}

    def evaluate(
        data,
        alpha,
        car,
        gamma,
        sigma,
        *,
        nu=4,
        production_integer_nu=True,
    ):

        if production_integer_nu and nu != 4:

            raise ValueError(
                "Production integer-nu contract is locked to 4."
            )

        signature = (
            data["kind"],
            float(nu),
            production_integer_nu,
            tuple(
                (
                    key,
                    data[key].shape,
                    data[key].dtype.str,
                    data[key].tobytes(),
                )
                for key in (
                    "dy_a",
                    "dy_b",
                    "csy",
                    "tenure",
                    "weight",
                    "y",
                )
            ),
        )

        if signature not in cache:

            a = pt.dvector("alpha_dy")

            c = pt.dvector("car_csy")

            g = pt.dscalar("gamma_tenure")

            s = pt.dscalar("sigma")

            inputs = [a, c, g, s]

            if data["kind"] == "contrast":

                mean = student_t_contrast_mean(
                    a,
                    data["dy_a"],
                    data["dy_b"],
                    g,
                    data["tenure"],
                )

            else:

                mean = student_t_level_mean(
                    a,
                    c,
                    data["dy_a"],
                    data["dy_b"],
                    data["csy"],
                    g,
                    data["tenure"],
                )

            fixed_scale = student_t_fixed_scale(
                data["weight"]
            )

            scale = student_t_observation_scale(
                s,
                fixed_scale,
            )

            degrees_of_freedom = (
                int(nu)
                if production_integer_nu
                else np.float64(nu)
            )

            distribution = pm.StudentT.dist(
                nu=degrees_of_freedom,
                mu=mean,
                sigma=scale,
            )

            value = pt.sum(
                pm.logp(
                    distribution,
                    data["y"],
                )
            )

            gradients = pt.grad(
                value,
                inputs,
                disconnected_inputs="ignore",
                return_disconnected="zero",
            )

            outputs = [
                value,
                *gradients,
            ]

            assert all(
                output.dtype == "float64"
                for output in outputs
            )

            cache[signature] = pytensor.function(
                inputs,
                outputs,
                on_unused_input="ignore",
            )

        return cache[signature](
            np.asarray(alpha, dtype=np.float64),
            np.asarray(car, dtype=np.float64),
            np.float64(gamma),
            np.float64(sigma),
        )

    yield evaluate

    cache.clear()


def assert_modern_gradient_result(
    actual,
    expected,
    *,
    value_atol=MODERN_VALUE_ATOL,
    gradient_atol=MODERN_GRAD_ATOL,
    rtol=0.0,
):

    assert len(actual) == len(expected) == 5

    for i, (observed, reference) in enumerate(
        zip(actual, expected)
    ):

        observed = np.asarray(observed)

        reference = np.asarray(reference)

        assert observed.shape == reference.shape

        assert observed.dtype == np.float64

        assert np.isfinite(observed).all()

        np.testing.assert_allclose(
            observed,
            reference,
            atol=(
                value_atol
                if i == 0
                else gradient_atol
            ),
            rtol=rtol,
            err_msg=f"Modern output family {i}",
        )


# ==========================================================
# 1. Production analytical gradient equivalence
# ==========================================================


@pytest.mark.parametrize("channel", MODERN_CHANNELS)
@pytest.mark.parametrize("n_rows", [1, 8, 64, 1024])
@pytest.mark.parametrize("gamma", [-0.5, 0.0, 0.37])
@pytest.mark.parametrize("sigma", [0.1, 1.0, 10.0])
def test_modern_gradient_analytical_reference(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    n_rows,
    gamma,
    sigma,
):

    data = modern_gradient_populations[
        channel, n_rows
    ]

    alpha = data["alpha"]

    car = data["car"]

    actual = modern_gradient_evaluator(
        data,
        alpha,
        car,
        gamma,
        sigma,
    )

    expected = analytical_modern_gradient(
        data,
        alpha,
        car,
        gamma,
        sigma,
        production_integer_nu=True,
    )

    assert_modern_gradient_result(
        actual,
        expected,
    )


# ==========================================================
# 2. General degrees-of-freedom validation
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "pace_level"],
)
@pytest.mark.parametrize(
    "nu",
    [0.5, 1.0, 2.0, 4.0, 10.0, 30.0, 100.0],
)
@pytest.mark.parametrize(
    "sigma",
    [0.1, 1.0, 10.0],
)
def test_modern_gradient_general_float64_nu(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    nu,
    sigma,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    actual = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
        nu=nu,
        production_integer_nu=False,
    )

    expected = analytical_modern_gradient(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
        nu=nu,
    )

    assert_modern_gradient_result(
        actual,
        expected,
    )


# ==========================================================
# 3. Integer-nu normalisation offset independence
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "pace_level"],
)
@pytest.mark.parametrize(
    "n_rows",
    [1, 8, 64, 1024],
)
@pytest.mark.parametrize(
    "sigma",
    [0.05, 1.0, 10.0],
)
def test_modern_gradient_integer_nu_offset_independence(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    n_rows,
    sigma,
):

    data = modern_gradient_populations[
        channel, n_rows
    ]

    production = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
        production_integer_nu=True,
    )

    full64 = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
        production_integer_nu=False,
    )

    expected_offset = (
        n_rows * modern_integer_nu_offset(4)
    )

    np.testing.assert_allclose(
        production[0] - full64[0],
        expected_offset,
        atol=MODERN_VALUE_ATOL,
        rtol=0,
    )

    # The normalisation difference is parameter-independent.
    for observed, reference in zip(
        production[1:],
        full64[1:],
    ):

        np.testing.assert_array_equal(
            observed,
            reference,
        )


# ==========================================================
# 4. Independent fourth-order finite differences
# ==========================================================


def modern_finite_difference(
    data,
    alpha,
    car,
    gamma,
    sigma,
):

    n_alpha = len(alpha)

    n_car = len(car)

    x = np.concatenate(
        [
            alpha,
            car,
            [gamma, sigma],
        ]
    ).astype(np.float64)

    def evaluate(vector):

        return independent_modern_value(
            data,
            vector[:n_alpha],
            vector[n_alpha:n_alpha + n_car],
            vector[-2],
            vector[-1],
        )

    gradient = np.zeros_like(x)

    for i in range(len(x)):

        h = MODERN_FD_STEP * max(
            1.0,
            abs(x[i]),
        )

        if i == len(x) - 1:

            h = min(
                h,
                sigma / 10.0,
            )

        xp2 = x.copy()

        xp1 = x.copy()

        xm1 = x.copy()

        xm2 = x.copy()

        xp2[i] += 2.0 * h

        xp1[i] += h

        xm1[i] -= h

        xm2[i] -= 2.0 * h

        gradient[i] = (
            -evaluate(xp2)
            + 8.0 * evaluate(xp1)
            - 8.0 * evaluate(xm1)
            + evaluate(xm2)
        ) / (12.0 * h)

    return (
        gradient[:n_alpha],
        gradient[n_alpha:n_alpha + n_car],
        gradient[-2],
        gradient[-1],
    )


@pytest.mark.parametrize("channel", MODERN_CHANNELS)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("sigma", [0.5, 1.5, 3.0])
def test_modern_gradient_finite_difference(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    seed,
    sigma,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    rng = np.random.default_rng(seed)

    alpha = rng.normal(
        size=len(data["alpha"])
    )

    car = rng.normal(
        size=len(data["car"])
    )

    gamma = float(rng.normal())

    actual = modern_gradient_evaluator(
        data,
        alpha,
        car,
        gamma,
        sigma,
    )

    expected = modern_finite_difference(
        data,
        alpha,
        car,
        gamma,
        sigma,
    )

    for observed, reference in zip(
        actual[1:],
        expected,
    ):

        np.testing.assert_allclose(
            observed,
            reference,
            atol=MODERN_FD_ATOL,
            rtol=MODERN_FD_RTOL,
        )


# ==========================================================
# 5. Zero-residual gradient identity
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "pace_level"],
)
@pytest.mark.parametrize("n_rows", [1, 8, 64])
@pytest.mark.parametrize("sigma", [0.1, 1.0, 10.0])
def test_modern_gradient_zero_residual(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    n_rows,
    sigma,
):

    data = copy_modern_gradient_population(
        modern_gradient_populations[
            channel, n_rows
        ]
    )

    alpha = np.zeros_like(data["alpha"])

    car = np.zeros_like(data["car"])

    data["y"] = np.zeros(n_rows)

    actual = modern_gradient_evaluator(
        data,
        alpha,
        car,
        0.0,
        sigma,
    )

    np.testing.assert_array_equal(
        actual[1],
        np.zeros_like(alpha),
    )

    np.testing.assert_array_equal(
        actual[2],
        np.zeros_like(car),
    )

    assert actual[3] == 0.0

    np.testing.assert_allclose(
        actual[4],
        -n_rows / sigma,
        atol=MODERN_GRAD_ATOL,
        rtol=0,
    )


# ==========================================================
# 6. Contrast translation and constructor independence
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "q_contrast"],
)
@pytest.mark.parametrize(
    "shift",
    [-100.0, -1.0, 0.0, 1.0, 100.0],
)
def test_modern_gradient_contrast_translation(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    shift,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    baseline = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        1.5,
    )

    actual = modern_gradient_evaluator(
        data,
        data["alpha"] + shift,
        data["car"] + shift,
        0.37,
        1.5,
    )

    assert_modern_gradient_result(
        actual,
        baseline,
    )

    np.testing.assert_allclose(
        actual[1].sum(),
        0.0,
        atol=MODERN_GRAD_ATOL,
        rtol=0,
    )

    np.testing.assert_array_equal(
        actual[2],
        np.zeros_like(data["car"]),
    )


# ==========================================================
# 7. Level driver-constructor compensation
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_level", "q1_level"],
)
@pytest.mark.parametrize(
    "shift",
    [-100.0, -1.0, 0.0, 1.0, 100.0],
)
def test_modern_gradient_level_compensation(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    shift,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    baseline = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        1.5,
    )

    actual = modern_gradient_evaluator(
        data,
        data["alpha"] + shift,
        data["car"] - shift,
        0.37,
        1.5,
    )

    assert_modern_gradient_result(
        actual,
        baseline,
    )

    np.testing.assert_allclose(
        actual[1].sum() - actual[2].sum(),
        0.0,
        atol=MODERN_GRAD_ATOL,
        rtol=0,
    )


# ==========================================================
# 8. Teammate swap invariance
# ==========================================================


@pytest.mark.parametrize("channel", MODERN_CHANNELS)
@pytest.mark.parametrize("gamma", [-0.5, 0.0, 0.37])
def test_modern_gradient_teammate_swap(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    gamma,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    swapped = copy_modern_gradient_population(
        data
    )

    swapped["dy_a"] = data["dy_b"].copy()

    swapped["dy_b"] = data["dy_a"].copy()

    if data["kind"] == "contrast":

        swapped["tenure"] *= -1.0

        swapped["y"] *= -1.0

    baseline = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        gamma,
        1.5,
    )

    actual = modern_gradient_evaluator(
        swapped,
        data["alpha"],
        data["car"],
        gamma,
        1.5,
    )

    assert_modern_gradient_result(
        actual,
        baseline,
    )


# ==========================================================
# 9. Weight and sigma compensation
# ==========================================================


@pytest.mark.parametrize("channel", MODERN_CHANNELS)
@pytest.mark.parametrize(
    "factor",
    [0.01, 0.1, 0.5, 2.0, 10.0, 100.0],
)
def test_modern_gradient_weight_sigma_compensation(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    factor,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    modified = copy_modern_gradient_population(
        data
    )

    modified["weight"] *= factor ** 2

    baseline = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        1.5,
    )

    actual = modern_gradient_evaluator(
        modified,
        data["alpha"],
        data["car"],
        0.37,
        1.5 * factor,
    )

    expected = (
        baseline[0],
        baseline[1],
        baseline[2],
        baseline[3],
        baseline[4] / factor,
    )

    assert_modern_gradient_result(
        actual,
        expected,
    )


# ==========================================================
# 10. Unused-state gradients must be exactly zero
# ==========================================================


@pytest.mark.parametrize("channel", MODERN_CHANNELS)
@pytest.mark.parametrize(
    "magnitude",
    [-1e12, -1e6, 0.0, 1e6, 1e12],
)
def test_modern_gradient_unused_states_exact_zero(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    magnitude,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    alpha = data["alpha"].copy()

    car = data["car"].copy()

    baseline = modern_gradient_evaluator(
        data,
        alpha,
        car,
        0.37,
        1.5,
    )

    alpha[-2:] = [
        magnitude,
        -magnitude,
    ]

    car[-2:] = [
        magnitude,
        -magnitude,
    ]

    actual = modern_gradient_evaluator(
        data,
        alpha,
        car,
        0.37,
        1.5,
    )

    np.testing.assert_array_equal(
        actual[1][-2:],
        np.zeros(2),
    )

    np.testing.assert_array_equal(
        actual[2][-2:],
        np.zeros(2),
    )

    assert_modern_gradient_result(
        actual,
        baseline,
    )


# ==========================================================
# 11. Random parameter configurations
# ==========================================================


@pytest.mark.parametrize("channel", MODERN_CHANNELS)
@pytest.mark.parametrize("seed", range(5))
def test_modern_gradient_random_parameters(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    seed,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    rng = np.random.default_rng(seed)

    for _ in range(10):

        alpha = rng.normal(
            size=len(data["alpha"])
        )

        car = rng.normal(
            size=len(data["car"])
        )

        gamma = float(rng.normal())

        sigma = float(
            np.exp(
                rng.uniform(-2.0, 2.0)
            )
        )

        actual = modern_gradient_evaluator(
            data,
            alpha,
            car,
            gamma,
            sigma,
        )

        expected = analytical_modern_gradient(
            data,
            alpha,
            car,
            gamma,
            sigma,
            production_integer_nu=True,
        )

        assert_modern_gradient_result(
            actual,
            expected,
        )


# ==========================================================
# 12. Numerical stress tests
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "pace_level"],
)
@pytest.mark.parametrize(
    "latent_scale",
    [1e-6, 1.0, 1e6],
)
@pytest.mark.parametrize(
    "sigma",
    [1e-6, 1.0, 1e6],
)
def test_modern_gradient_extreme_parameters(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    latent_scale,
    sigma,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    alpha = latent_scale * data["alpha"]

    car = latent_scale * data["car"]

    gamma = latent_scale * 0.37

    actual = modern_gradient_evaluator(
        data,
        alpha,
        car,
        gamma,
        sigma,
    )

    expected = analytical_modern_gradient(
        data,
        alpha,
        car,
        gamma,
        sigma,
        production_integer_nu=True,
    )

    assert_modern_gradient_result(
        actual,
        expected,
        value_atol=MODERN_STRESS_VALUE_ATOL,
        gradient_atol=MODERN_STRESS_GRAD_ATOL,
        rtol=MODERN_STRESS_RTOL,
    )


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "pace_level"],
)
@pytest.mark.parametrize(
    "sigma",
    [1e-6, 1.0, 1e6],
)
def test_modern_gradient_extreme_weights(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
    sigma,
):

    data = copy_modern_gradient_population(
        modern_gradient_populations[
            channel, 64
        ]
    )

    data["weight"] = np.geomspace(
        1e-12,
        1e12,
        len(data["y"]),
    )

    actual = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
    )

    expected = analytical_modern_gradient(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
        production_integer_nu=True,
    )

    assert_modern_gradient_result(
        actual,
        expected,
        value_atol=MODERN_STRESS_VALUE_ATOL,
        gradient_atol=MODERN_STRESS_GRAD_ATOL,
        rtol=MODERN_STRESS_RTOL,
    )


# ==========================================================
# 13. Input protection and repeatability
# ==========================================================


@pytest.mark.parametrize("channel", MODERN_CHANNELS)
def test_modern_gradient_inputs_unchanged(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    before = copy_modern_gradient_population(
        data
    )

    modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        1.5,
    )

    for key in data:

        if isinstance(data[key], np.ndarray):

            np.testing.assert_array_equal(
                data[key],
                before[key],
            )

        else:

            assert data[key] == before[key]


@pytest.mark.parametrize("channel", MODERN_CHANNELS)
def test_modern_gradient_repeatability(
    modern_gradient_evaluator,
    modern_gradient_populations,
    channel,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    baseline = modern_gradient_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        1.5,
    )

    for _ in range(10):

        actual = modern_gradient_evaluator(
            data,
            data["alpha"],
            data["car"],
            0.37,
            1.5,
        )

        for observed, reference in zip(
            actual,
            baseline,
        ):

            np.testing.assert_array_equal(
                observed,
                reference,
            )



# ==========================================================
# JAX likelihood backend equivalence tests
# ==========================================================


JAX_VALUE_ATOL = 1e-10

JAX_GRADIENT_ATOL = 1e-9

JAX_STRESS_VALUE_ATOL = 1e-7

JAX_STRESS_GRADIENT_ATOL = 1e-6

JAX_STRESS_RTOL = 1e-8


@pytest.fixture(scope="module")
def likelihood_jax_backend():

    jax = pytest.importorskip("jax")

    pytest.importorskip("jaxlib")

    jax.config.update(
        "jax_enable_x64",
        True,
    )

    import jax.numpy as jnp

    from pytensor.link.jax.dispatch import jax_funcify

    assert jax.config.jax_enable_x64

    assert jnp.asarray(
        1.0,
        dtype=jnp.float64,
    ).dtype == jnp.float64

    return jax, jnp, jax_funcify


def compile_likelihood_backend_paths(
    value,
    inputs,
    backend,
):

    jax, jnp, jax_funcify = backend

    gradients = pt.grad(
        value,
        inputs,
        disconnected_inputs="ignore",
        return_disconnected="zero",
    )

    outputs = [
        value,
        *gradients,
    ]

    assert all(
        output.dtype == "float64"
        for output in outputs
    )

    default_function = pytensor.function(
        inputs,
        outputs,
        on_unused_input="ignore",
    )

    symbolic_jax_function = pytensor.function(
        inputs,
        outputs,
        mode="JAX",
        on_unused_input="ignore",
    )

    scalar_function = pytensor.function(
        inputs,
        value,
        on_unused_input="ignore",
    )

    converted_scalar = jax_funcify(
        scalar_function.maker.fgraph
    )

    def scalar_logp(*args):

        result = converted_scalar(*args)

        if isinstance(result, (tuple, list)):

            assert len(result) == 1

            return result[0]

        return result

    native_jax_function = jax.jit(
        jax.value_and_grad(
            scalar_logp,
            argnums=tuple(
                range(len(inputs))
            ),
        )
    )

    def evaluate(*args):

        numpy_args = [
            np.asarray(
                arg,
                dtype=np.float64,
            )
            for arg in args
        ]

        jax_args = [
            jnp.asarray(
                arg,
                dtype=jnp.float64,
            )
            for arg in numpy_args
        ]

        default = default_function(
            *numpy_args
        )

        symbolic_jax = symbolic_jax_function(
            *numpy_args
        )

        native_value, native_gradients = (
            native_jax_function(
                *jax_args
            )
        )

        return {
            "default": tuple(
                np.asarray(item)
                for item in default
            ),
            "symbolic_jax": tuple(
                np.asarray(item)
                for item in symbolic_jax
            ),
            "native_jax": tuple(
                np.asarray(item)
                for item in (
                    native_value,
                    *native_gradients,
                )
            ),
        }

    return evaluate


def assert_likelihood_backend_equivalence(
    results,
    reference,
    *,
    stress=False,
):

    value_atol = (
        JAX_STRESS_VALUE_ATOL
        if stress
        else JAX_VALUE_ATOL
    )

    gradient_atol = (
        JAX_STRESS_GRADIENT_ATOL
        if stress
        else JAX_GRADIENT_ATOL
    )

    rtol = (
        JAX_STRESS_RTOL
        if stress
        else 0.0
    )

    assert set(results) == {
        "default",
        "symbolic_jax",
        "native_jax",
    }

    for backend_name, outputs in results.items():

        assert len(outputs) == len(reference)

        for i, (actual, expected) in enumerate(
            zip(outputs, reference)
        ):

            actual = np.asarray(actual)

            expected = np.asarray(expected)

            assert actual.shape == expected.shape

            assert actual.dtype == np.float64

            assert np.isfinite(actual).all()

            np.testing.assert_allclose(
                actual,
                expected,
                atol=(
                    value_atol
                    if i == 0
                    else gradient_atol
                ),
                rtol=rtol,
                err_msg=(
                    f"{backend_name}: "
                    f"reference output family {i}"
                ),
            )

    pairs = (
        ("default", "symbolic_jax"),
        ("default", "native_jax"),
        ("symbolic_jax", "native_jax"),
    )

    for left, right in pairs:

        for i, (actual, expected) in enumerate(
            zip(
                results[left],
                results[right],
            )
        ):

            np.testing.assert_allclose(
                actual,
                expected,
                atol=(
                    value_atol
                    if i == 0
                    else gradient_atol
                ),
                rtol=rtol,
                err_msg=(
                    f"{left} versus {right}: "
                    f"output family {i}"
                ),
            )


# ==========================================================
# Independent historical ranking reference
# ==========================================================


def make_jax_historical_population(
    field_sizes,
    *,
    seed=42,
    padding=0,
):

    rng = np.random.default_rng(seed)

    n_drivers = 40

    n_constructors = 15

    n_races = len(field_sizes)

    max_field = max(field_sizes) + padding

    shape = (
        n_races,
        max_field,
    )

    # Reserve final state indices for padding only.
    dy = np.full(
        shape,
        n_drivers - 1,
        dtype=np.int64,
    )

    csy = np.full(
        shape,
        n_constructors - 1,
        dtype=np.int64,
    )

    tenure = np.zeros(
        shape,
        dtype=np.float64,
    )

    valid = np.zeros(
        shape,
        dtype=bool,
    )

    choice = np.zeros(
        shape,
        dtype=bool,
    )

    for i, n in enumerate(field_sizes):

        dy[i, :n] = rng.choice(
            n_drivers - 2,
            size=n,
            replace=False,
        )

        csy[i, :n] = rng.integers(
            0,
            n_constructors - 2,
            size=n,
        )

        tenure[i, :n] = rng.normal(
            size=n,
        )

        valid[i, :n] = True

        choice[i, :n - 1] = True

    packed = {
        "dy": dy,
        "csy": csy,
        "tenure": tenure,
        "valid": valid,
        "choice": choice,
        "candidate_mask": np.triu(
            np.ones(
                (max_field, max_field),
                dtype=bool,
            )
        ),
        "raceId": np.arange(
            n_races,
            dtype=np.int64,
        ),
        "year": np.full(
            n_races,
            1990,
            dtype=np.int64,
        ),
        "n_races": n_races,
        "max_field": max_field,
    }

    alpha = rng.normal(
        size=n_drivers
    )

    car = rng.normal(
        size=n_constructors
    )

    return packed, alpha, car


def independent_jax_historical_reference(
    packed,
    alpha,
    car,
    gamma,
    temperature,
):

    from scipy.special import logsumexp

    value = 0.0

    alpha_gradient = np.zeros_like(alpha)

    car_gradient = np.zeros_like(car)

    gamma_gradient = 0.0

    temperature_gradient = 0.0

    for i in range(packed["n_races"]):

        mask = packed["valid"][i]

        dy = packed["dy"][i, mask]

        csy = packed["csy"][i, mask]

        tenure = packed["tenure"][i, mask]

        scores = (
            alpha[dy]
            + car[csy]
            + gamma * tenure
        )

        z = scores / temperature

        score_gradient = np.zeros_like(scores)

        for j in range(len(scores) - 1):

            remaining = z[j:]

            denominator = logsumexp(
                remaining
            )

            probability = np.exp(
                remaining - denominator
            )

            value += z[j] - denominator

            score_gradient[j] += (
                1.0 / temperature
            )

            score_gradient[j:] -= (
                probability / temperature
            )

            temperature_gradient += (
                np.dot(
                    probability,
                    scores[j:],
                )
                - scores[j]
            ) / temperature ** 2

        np.add.at(
            alpha_gradient,
            dy,
            score_gradient,
        )

        np.add.at(
            car_gradient,
            csy,
            score_gradient,
        )

        gamma_gradient += np.dot(
            score_gradient,
            tenure,
        )

    return (
        np.float64(value),
        alpha_gradient,
        car_gradient,
        np.float64(gamma_gradient),
        np.float64(temperature_gradient),
    )


# ==========================================================
# Cached historical backend evaluator
# ==========================================================


@pytest.fixture(scope="module")
def jax_historical_evaluator(
    likelihood_jax_backend,
):

    cache = {}

    def evaluate(
        packed,
        alpha,
        car,
        gamma,
        temperature,
    ):

        signature = tuple(
            (
                key,
                packed[key].shape,
                packed[key].dtype.str,
                packed[key].tobytes(),
            )
            for key in (
                "dy",
                "csy",
                "tenure",
                "valid",
                "choice",
                "candidate_mask",
            )
        )

        if signature not in cache:

            a = pt.dvector("jax_alpha")

            c = pt.dvector("jax_car")

            g = pt.dscalar("jax_gamma")

            t = pt.dscalar("jax_temperature")

            value = plackett_luce_logp_vectorized(
                packed,
                a,
                c,
                g,
                t,
            )

            cache[signature] = (
                compile_likelihood_backend_paths(
                    value,
                    [a, c, g, t],
                    likelihood_jax_backend,
                )
            )

        return cache[signature](
            alpha,
            car,
            gamma,
            temperature,
        )

    yield evaluate

    cache.clear()


# ==========================================================
# Cached modern backend evaluator
# ==========================================================


@pytest.fixture(scope="module")
def jax_modern_evaluator(
    likelihood_jax_backend,
):

    cache = {}

    def evaluate(
        data,
        alpha,
        car,
        gamma,
        sigma,
        *,
        production_integer_nu=True,
    ):

        signature = (
            data["kind"],
            production_integer_nu,
            tuple(
                (
                    key,
                    data[key].shape,
                    data[key].dtype.str,
                    data[key].tobytes(),
                )
                for key in (
                    "dy_a",
                    "dy_b",
                    "csy",
                    "tenure",
                    "weight",
                    "y",
                )
            ),
        )

        if signature not in cache:

            a = pt.dvector("jax_alpha")

            c = pt.dvector("jax_car")

            g = pt.dscalar("jax_gamma")

            s = pt.dscalar("jax_sigma")

            if data["kind"] == "contrast":

                mean = student_t_contrast_mean(
                    a,
                    data["dy_a"],
                    data["dy_b"],
                    g,
                    data["tenure"],
                )

            else:

                mean = student_t_level_mean(
                    a,
                    c,
                    data["dy_a"],
                    data["dy_b"],
                    data["csy"],
                    g,
                    data["tenure"],
                )

            scale = student_t_observation_scale(
                s,
                student_t_fixed_scale(
                    data["weight"]
                ),
            )

            nu = (
                4
                if production_integer_nu
                else np.float64(4.0)
            )

            value = pt.sum(
                pm.logp(
                    pm.StudentT.dist(
                        nu=nu,
                        mu=mean,
                        sigma=scale,
                    ),
                    data["y"],
                )
            )

            cache[signature] = (
                compile_likelihood_backend_paths(
                    value,
                    [a, c, g, s],
                    likelihood_jax_backend,
                )
            )

        return cache[signature](
            alpha,
            car,
            gamma,
            sigma,
        )

    yield evaluate

    cache.clear()


# ==========================================================
# Historical ordinary backend equivalence
# ==========================================================


@pytest.mark.parametrize(
    "field_sizes",
    [
        (2,),
        (3,),
        (8,),
        (28,),
        (2, 5, 8, 14),
        (14, 20, 28),
    ],
)
@pytest.mark.parametrize(
    "temperature",
    [0.1, 0.5, 1.5, 2.0, 10.0],
)
@pytest.mark.parametrize(
    "gamma",
    [-0.5, 0.37],
)
def test_jax_historical_backend_reference(
    jax_historical_evaluator,
    field_sizes,
    temperature,
    gamma,
):

    packed, alpha, car = (
        make_jax_historical_population(
            field_sizes
        )
    )

    actual = jax_historical_evaluator(
        packed,
        alpha,
        car,
        gamma,
        temperature,
    )

    reference = (
        independent_jax_historical_reference(
            packed,
            alpha,
            car,
            gamma,
            temperature,
        )
    )

    assert_likelihood_backend_equivalence(
        actual,
        reference,
    )


# ==========================================================
# Historical stress backend equivalence
# ==========================================================


@pytest.mark.parametrize(
    "latent_scale",
    [1e-4, 1.0, 1e4],
)
@pytest.mark.parametrize(
    "temperature",
    [0.01, 1.0, 100.0],
)
def test_jax_historical_backend_stress(
    jax_historical_evaluator,
    latent_scale,
    temperature,
):

    packed, alpha, car = (
        make_jax_historical_population(
            (2, 8, 14, 28),
            padding=5,
        )
    )

    alpha *= latent_scale

    car *= latent_scale

    gamma = 0.37 * latent_scale

    actual = jax_historical_evaluator(
        packed,
        alpha,
        car,
        gamma,
        temperature,
    )

    reference = (
        independent_jax_historical_reference(
            packed,
            alpha,
            car,
            gamma,
            temperature,
        )
    )

    assert_likelihood_backend_equivalence(
        actual,
        reference,
        stress=True,
    )


# ==========================================================
# Historical unused and padding-only states
# ==========================================================


@pytest.mark.parametrize(
    "magnitude",
    [-1e12, -1e6, 0.0, 1e6, 1e12],
)
def test_jax_historical_backend_padding_zero(
    jax_historical_evaluator,
    magnitude,
):

    packed, alpha, car = (
        make_jax_historical_population(
            (2, 5, 8),
            padding=5,
        )
    )

    alpha[-2:] = magnitude

    car[-2:] = -magnitude

    actual = jax_historical_evaluator(
        packed,
        alpha,
        car,
        0.37,
        1.5,
    )

    reference = (
        independent_jax_historical_reference(
            packed,
            alpha,
            car,
            0.37,
            1.5,
        )
    )

    assert_likelihood_backend_equivalence(
        actual,
        reference,
    )

    for outputs in actual.values():

        np.testing.assert_array_equal(
            outputs[1][-2:],
            np.zeros(2),
        )

        np.testing.assert_array_equal(
            outputs[2][-2:],
            np.zeros(2),
        )


# ==========================================================
# Modern ordinary backend equivalence
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    MODERN_CHANNELS,
)
@pytest.mark.parametrize(
    "n_rows",
    [1, 64, 1024],
)
@pytest.mark.parametrize(
    "sigma",
    [0.1, 1.0, 10.0],
)
@pytest.mark.parametrize(
    "gamma",
    [-0.5, 0.37],
)
def test_jax_modern_backend_reference(
    jax_modern_evaluator,
    modern_gradient_populations,
    channel,
    n_rows,
    sigma,
    gamma,
):

    data = modern_gradient_populations[
        channel, n_rows
    ]

    actual = jax_modern_evaluator(
        data,
        data["alpha"],
        data["car"],
        gamma,
        sigma,
    )

    reference = analytical_modern_gradient(
        data,
        data["alpha"],
        data["car"],
        gamma,
        sigma,
        production_integer_nu=True,
    )

    assert_likelihood_backend_equivalence(
        actual,
        reference,
    )


# ==========================================================
# Modern integer-nu gradient independence
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "pace_level"],
)
@pytest.mark.parametrize(
    "n_rows",
    [1, 64, 1024],
)
@pytest.mark.parametrize(
    "sigma",
    [0.1, 1.0, 10.0],
)
def test_jax_modern_backend_integer_nu(
    jax_modern_evaluator,
    modern_gradient_populations,
    channel,
    n_rows,
    sigma,
):

    data = modern_gradient_populations[
        channel, n_rows
    ]

    production = jax_modern_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
        production_integer_nu=True,
    )

    full64 = jax_modern_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
        production_integer_nu=False,
    )

    production_reference = (
        analytical_modern_gradient(
            data,
            data["alpha"],
            data["car"],
            0.37,
            sigma,
            production_integer_nu=True,
        )
    )

    full64_reference = (
        analytical_modern_gradient(
            data,
            data["alpha"],
            data["car"],
            0.37,
            sigma,
            production_integer_nu=False,
        )
    )

    assert_likelihood_backend_equivalence(
        production,
        production_reference,
    )

    assert_likelihood_backend_equivalence(
        full64,
        full64_reference,
    )

    expected_offset = (
        n_rows * modern_integer_nu_offset(4)
    )

    for backend_name in production:

        observed = production[backend_name]

        reference = full64[backend_name]

        np.testing.assert_allclose(
            observed[0] - reference[0],
            expected_offset,
            atol=JAX_VALUE_ATOL,
            rtol=0,
        )

        for a, b in zip(
            observed[1:],
            reference[1:],
        ):

            np.testing.assert_array_equal(
                a,
                b,
            )


# ==========================================================
# Modern extreme latent and noise parameters
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "pace_level"],
)
@pytest.mark.parametrize(
    "latent_scale",
    [1e-6, 1.0, 1e6],
)
@pytest.mark.parametrize(
    "sigma",
    [1e-6, 1.0, 1e6],
)
def test_jax_modern_backend_stress(
    jax_modern_evaluator,
    modern_gradient_populations,
    channel,
    latent_scale,
    sigma,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    alpha = latent_scale * data["alpha"]

    car = latent_scale * data["car"]

    gamma = latent_scale * 0.37

    actual = jax_modern_evaluator(
        data,
        alpha,
        car,
        gamma,
        sigma,
    )

    reference = analytical_modern_gradient(
        data,
        alpha,
        car,
        gamma,
        sigma,
        production_integer_nu=True,
    )

    assert_likelihood_backend_equivalence(
        actual,
        reference,
        stress=True,
    )


# ==========================================================
# Modern extreme observation weights
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    ["pace_contrast", "pace_level"],
)
@pytest.mark.parametrize(
    "sigma",
    [1e-6, 1.0, 1e6],
)
def test_jax_modern_backend_extreme_weights(
    jax_modern_evaluator,
    modern_gradient_populations,
    channel,
    sigma,
):

    data = copy_modern_gradient_population(
        modern_gradient_populations[
            channel, 64
        ]
    )

    data["weight"] = np.geomspace(
        1e-12,
        1e12,
        len(data["y"]),
    )

    actual = jax_modern_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
    )

    reference = analytical_modern_gradient(
        data,
        data["alpha"],
        data["car"],
        0.37,
        sigma,
        production_integer_nu=True,
    )

    assert_likelihood_backend_equivalence(
        actual,
        reference,
        stress=True,
    )


# ==========================================================
# Modern unused-state gradients
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    MODERN_CHANNELS,
)
@pytest.mark.parametrize(
    "magnitude",
    [-1e12, 0.0, 1e12],
)
def test_jax_modern_backend_unused_states(
    jax_modern_evaluator,
    modern_gradient_populations,
    channel,
    magnitude,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    alpha = data["alpha"].copy()

    car = data["car"].copy()

    alpha[-2:] = magnitude

    car[-2:] = -magnitude

    actual = jax_modern_evaluator(
        data,
        alpha,
        car,
        0.37,
        1.5,
    )

    reference = analytical_modern_gradient(
        data,
        alpha,
        car,
        0.37,
        1.5,
        production_integer_nu=True,
    )

    assert_likelihood_backend_equivalence(
        actual,
        reference,
    )

    for outputs in actual.values():

        np.testing.assert_array_equal(
            outputs[1][-2:],
            np.zeros(2),
        )

        np.testing.assert_array_equal(
            outputs[2][-2:],
            np.zeros(2),
        )

        if data["kind"] == "contrast":

            np.testing.assert_array_equal(
                outputs[2],
                np.zeros_like(car),
            )


# ==========================================================
# Random modern backend configurations
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    MODERN_CHANNELS,
)
@pytest.mark.parametrize(
    "seed",
    range(5),
)
def test_jax_modern_backend_random_parameters(
    jax_modern_evaluator,
    modern_gradient_populations,
    channel,
    seed,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    rng = np.random.default_rng(seed)

    for _ in range(5):

        alpha = rng.normal(
            size=len(data["alpha"])
        )

        car = rng.normal(
            size=len(data["car"])
        )

        gamma = float(
            rng.normal()
        )

        sigma = float(
            np.exp(
                rng.uniform(-2.0, 2.0)
            )
        )

        actual = jax_modern_evaluator(
            data,
            alpha,
            car,
            gamma,
            sigma,
        )

        reference = analytical_modern_gradient(
            data,
            alpha,
            car,
            gamma,
            sigma,
            production_integer_nu=True,
        )

        assert_likelihood_backend_equivalence(
            actual,
            reference,
        )


# ==========================================================
# Backend repeatability
# ==========================================================


@pytest.mark.parametrize(
    "channel",
    MODERN_CHANNELS,
)
def test_jax_modern_backend_repeatability(
    jax_modern_evaluator,
    modern_gradient_populations,
    channel,
):

    data = modern_gradient_populations[
        channel, 64
    ]

    baseline = jax_modern_evaluator(
        data,
        data["alpha"],
        data["car"],
        0.37,
        1.5,
    )

    for _ in range(5):

        actual = jax_modern_evaluator(
            data,
            data["alpha"],
            data["car"],
            0.37,
            1.5,
        )

        for backend_name in baseline:

            for a, b in zip(
                actual[backend_name],
                baseline[backend_name],
            ):

                np.testing.assert_array_equal(
                    a,
                    b,
                )
