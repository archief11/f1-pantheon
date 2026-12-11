"""Numerical regression against the frozen Round 21 likelihood benchmarks.

The local benchmark directory is deliberately excluded from Git.

A fresh clone without benchmarks skips this module. An existing but
incomplete or inconsistent benchmark directory fails validation.

Frozen reference values must never be regenerated from the implementation
under test.
"""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from pantheon.config import ProjectPaths, live_config


# ==========================================================
# Frozen Round 21 benchmark contract
# ==========================================================


REFERENCE_RELEASE = "v2.2-live-r21"

REFERENCE_YEAR = 2026

REFERENCE_POINTS = (
    "initial",
    "latent_perturbation",
    "global_perturbation",
    "joint_perturbation",
    "larger_joint_perturbation",
)

LATENT_PARAMETER_SHAPES = {
    "theta_z": (259,),
    "drift_z": (985,),
    "car_z": (555,),
}

POSITIVE_PARAMETER_NAMES = (
    "sigma_driver_base",
    "sigma_driver_drift",
    "sigma_car",
    "gamma_tenure",
    "sigma_pace_contrast",
    "sigma_pace_level",
    "sigma_q_contrast",
    "sigma_q_level",
    "tau_hist_quali",
    "tau_hist_race",
)

TRANSFORMED_PARAMETER_SHAPES = {
    **LATENT_PARAMETER_SHAPES,
    **{
        f"{name}_log__": ()
        for name in POSITIVE_PARAMETER_NAMES
    },
}

PRIOR_COMPONENT_NAMES = (
    "sigma_driver_base",
    "theta_z",
    "sigma_driver_drift",
    "drift_z",
    "sigma_car",
    "car_z",
    "gamma_tenure",
    "sigma_pace_contrast",
    "sigma_pace_level",
    "sigma_q_contrast",
    "sigma_q_level",
    "tau_hist_quali",
    "tau_hist_race",
)

MODERN_SPECS = (
    (
        "pace_contrast",
        "like_pace_contrast",
        "sigma_pace_contrast",
        "contrast",
        5258,
    ),
    (
        "pace_level",
        "like_pace_level",
        "sigma_pace_level",
        "level",
        5258,
    ),
    (
        "q_contrast",
        "like_q_contrast",
        "sigma_q_contrast",
        "contrast",
        9427,
    ),
    (
        "q1_level",
        "like_q_level",
        "sigma_q_level",
        "level",
        5159,
    ),
)

HISTORICAL_SPECS = (
    (
        "hist_q_pack",
        "like_hist_quali",
        "tau_hist_quali",
        224,
        28,
        5726,
        5502,
    ),
    (
        "hist_race_pack",
        "like_hist_race",
        "tau_hist_race",
        205,
        20,
        2490,
        2285,
    ),
)

LIKELIHOOD_COMPONENT_NAMES = (
    *(spec[1] for spec in MODERN_SPECS),
    *(spec[1] for spec in HISTORICAL_SPECS),
)

OPERATOR_SPECS = {
    "L_driver": ((1244, 985), 4946),
    "P_driver": ((1244, 1244), 36076),
    "P_car": ((555, 555), 7169),
}

PACK_ARRAY_NAMES = (
    "dy",
    "csy",
    "tenure",
    "valid",
    "choice",
    "candidate_mask",
    "raceId",
    "year",
)

FROZEN_VALUE_ATOL = 1e-8

FROZEN_VALUE_RTOL = 0.0

LATENT_RECONSTRUCTION_ATOL = 1e-12

FROZEN_GRADIENT_ATOL = 1e-8


# ==========================================================
# Benchmark location and integrity helpers
# ==========================================================


PROJECT_PATHS = ProjectPaths.discover()

BENCHMARK_ROOT = (
    PROJECT_PATHS.benchmarks_dir
    / REFERENCE_RELEASE
    / "deterministic_inputs"
)

pytestmark = pytest.mark.skipif(
    not BENCHMARK_ROOT.exists(),
    reason="Local frozen Round 21 benchmarks are unavailable.",
)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def directory_fingerprints(root):

    return {
        path.relative_to(root).as_posix():
            sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def require_file(path):

    assert path.is_file(), (
        f"Missing frozen benchmark file: {path}"
    )

    return path


# ==========================================================
# Module-scoped benchmark fixtures
# ==========================================================


@pytest.fixture(scope="module")
def frozen_root():

    assert BENCHMARK_ROOT.is_dir(), (
        f"Invalid benchmark directory: {BENCHMARK_ROOT}"
    )

    return BENCHMARK_ROOT


@pytest.fixture(scope="module", autouse=True)
def protect_frozen_benchmarks(frozen_root):

    before = directory_fingerprints(
        frozen_root
    )

    assert before, (
        "Frozen benchmark directory is empty."
    )

    yield

    after = directory_fingerprints(
        frozen_root
    )

    assert after == before, (
        "Frozen benchmark files changed during regression tests."
    )


@pytest.fixture(scope="module")
def frozen_config():

    return live_config(
        PROJECT_PATHS,
        live_year=REFERENCE_YEAR,
    )


@pytest.fixture(scope="module")
def frozen_logp_table(frozen_root):

    path = require_file(
        frozen_root
        / "log_probability"
        / "expected_log_probability.csv"
    )

    table = pd.read_csv(
        path,
        float_precision="round_trip",
    )

    return table.set_index("point")


@pytest.fixture(scope="module")
def frozen_parameter_points(frozen_root):

    points = {}

    for name in REFERENCE_POINTS:

        path = require_file(
            frozen_root
            / "log_probability"
            / f"{name}.npz"
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as archive:

            points[name] = {
                key: archive[key].copy()
                for key in archive.files
            }

    return points


@pytest.fixture(scope="module")
def frozen_operators(frozen_root):

    return {
        name: sp.load_npz(
            require_file(
                frozen_root
                / "operators"
                / f"{name}.npz"
            )
        )
        for name in OPERATOR_SPECS
    }


@pytest.fixture(scope="module")
def frozen_driver_mapping(frozen_root):

    return np.load(
        require_file(
            frozen_root
            / "index"
            / "dy_to_driver.npy"
        ),
        allow_pickle=False,
    )


@pytest.fixture(scope="module")
def frozen_modern_tables(frozen_root):

    # These are trusted, locally generated benchmark pickles.
    # Do not load pickles obtained from untrusted sources.
    return {
        spec[0]: pd.read_pickle(
            require_file(
                frozen_root
                / "features"
                / f"{spec[0]}.pkl"
            )
        )
        for spec in MODERN_SPECS
    }


@pytest.fixture(scope="module")
def frozen_historical_packs(frozen_root):

    packs = {}

    for spec in HISTORICAL_SPECS:

        name = spec[0]

        path = require_file(
            frozen_root
            / "rankings"
            / f"{name}.npz"
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as archive:

            packed = {
                key: archive[key].copy()
                for key in archive.files
            }

        for key in ("n_races", "max_field"):

            packed[key] = int(
                packed[key].item()
            )

        packs[name] = packed

    return packs


# ==========================================================
# 1. Benchmark inventory
# ==========================================================


def test_frozen_likelihood_required_files(frozen_root):

    required = [
        "log_probability/expected_log_probability.csv",
        "log_probability/manifest.json",
        "index/dy_to_driver.npy",
    ]

    required.extend(
        f"log_probability/{name}.npz"
        for name in REFERENCE_POINTS
    )

    required.extend(
        f"operators/{name}.npz"
        for name in OPERATOR_SPECS
    )

    required.extend(
        f"features/{spec[0]}.pkl"
        for spec in MODERN_SPECS
    )

    required.extend(
        f"rankings/{spec[0]}.npz"
        for spec in HISTORICAL_SPECS
    )

    assert len(required) == 17

    for relative_path in required:

        require_file(
            frozen_root / relative_path
        )


def test_frozen_likelihood_configuration(frozen_config):

    assert frozen_config.ceiling_year == 2026

    assert frozen_config.historical_floor_year == 1982

    assert frozen_config.historical_ceiling_year == 1995

    assert frozen_config.modern_floor_year == 1996

    assert frozen_config.student_t_nu == 4

    assert type(
        frozen_config.student_t_nu
    ) is int

    assert frozen_config.rho_driver == 0.85


# ==========================================================
# 2. Frozen log-probability table
# ==========================================================


def test_frozen_logp_table_structure(frozen_logp_table):

    assert frozen_logp_table.shape == (5, 20)

    assert tuple(
        frozen_logp_table.index
    ) == REFERENCE_POINTS

    assert frozen_logp_table.index.is_unique

    assert frozen_logp_table.columns.is_unique

    assert set(
        frozen_logp_table.columns
    ) == {
        "total_logp",
        *PRIOR_COMPONENT_NAMES,
        *LIKELIHOOD_COMPONENT_NAMES,
    }


@pytest.mark.parametrize(
    "component",
    LIKELIHOOD_COMPONENT_NAMES,
)
def test_frozen_likelihood_component_values_finite(
    frozen_logp_table,
    component,
):

    values = frozen_logp_table[
        component
    ].to_numpy()

    assert values.shape == (5,)

    assert values.dtype == np.float64

    assert np.isfinite(values).all()


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_logp_component_sum(
    frozen_logp_table,
    point_name,
):

    row = frozen_logp_table.loc[
        point_name
    ]

    component_sum = row[
        [
            *PRIOR_COMPONENT_NAMES,
            *LIKELIHOOD_COMPONENT_NAMES,
        ]
    ].sum()

    np.testing.assert_allclose(
        component_sum,
        row["total_logp"],
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
    )


# ==========================================================
# 3. Transformed parameter point validation
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_parameter_point_structure(
    frozen_parameter_points,
    point_name,
):

    point = frozen_parameter_points[
        point_name
    ]

    assert set(point) == set(
        TRANSFORMED_PARAMETER_SHAPES
    )

    assert len(point) == 13

    assert sum(
        value.size
        for value in point.values()
    ) == 1809


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "parameter_name",
    tuple(TRANSFORMED_PARAMETER_SHAPES),
)
def test_frozen_parameter_shape_dtype_and_finiteness(
    frozen_parameter_points,
    point_name,
    parameter_name,
):

    value = frozen_parameter_points[
        point_name
    ][parameter_name]

    assert value.shape == (
        TRANSFORMED_PARAMETER_SHAPES[
            parameter_name
        ]
    )

    assert value.dtype == np.float64

    assert np.isfinite(value).all()


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "parameter_name",
    POSITIVE_PARAMETER_NAMES,
)
def test_frozen_positive_parameter_transform(
    frozen_parameter_points,
    point_name,
    parameter_name,
):

    transformed = frozen_parameter_points[
        point_name
    ][f"{parameter_name}_log__"]

    constrained = np.exp(
        transformed
    )

    assert np.isfinite(constrained)

    assert constrained > 0.0


@pytest.mark.parametrize(
    "point_name",
    ["initial", "global_perturbation"],
)
@pytest.mark.parametrize(
    "parameter_name",
    tuple(LATENT_PARAMETER_SHAPES),
)
def test_frozen_zero_latent_reference_points(
    frozen_parameter_points,
    point_name,
    parameter_name,
):

    value = frozen_parameter_points[
        point_name
    ][parameter_name]

    np.testing.assert_array_equal(
        value,
        np.zeros_like(value),
    )


# ==========================================================
# 4. Sparse operator validation
# ==========================================================


@pytest.mark.parametrize(
    "operator_name",
    tuple(OPERATOR_SPECS),
)
def test_frozen_operator_structure(
    frozen_operators,
    operator_name,
):

    matrix = frozen_operators[
        operator_name
    ]

    expected_shape, expected_nnz = (
        OPERATOR_SPECS[operator_name]
    )

    assert sp.isspmatrix_csr(matrix)

    assert matrix.shape == expected_shape

    assert matrix.nnz == expected_nnz

    assert matrix.dtype == np.float64

    assert np.isfinite(matrix.data).all()

    assert matrix.has_canonical_format

    assert matrix.has_sorted_indices

    matrix.check_format(
        full_check=True
    )


def test_frozen_driver_mapping_structure(
    frozen_driver_mapping,
):

    mapping = frozen_driver_mapping

    assert mapping.shape == (1244,)

    assert mapping.dtype == np.int64

    assert mapping.min() == 0

    assert mapping.max() == 258

    np.testing.assert_array_equal(
        np.unique(mapping),
        np.arange(259),
    )


# ==========================================================
# 5. Modern observation validation
# ==========================================================


@pytest.mark.parametrize(
    "spec",
    MODERN_SPECS,
    ids=[spec[0] for spec in MODERN_SPECS],
)
def test_frozen_modern_observation_structure(
    frozen_modern_tables,
    spec,
):

    name, _, _, kind, n_rows = spec

    table = frozen_modern_tables[name]

    assert len(table) == n_rows

    tenure_column = (
        "tenure_diff"
        if kind == "contrast"
        else "tenure_mean"
    )

    required = {
        "dy_a",
        "dy_b",
        "weight",
        "y",
        tenure_column,
    }

    if kind == "level":

        required.add("csy")

    assert required.issubset(
        table.columns
    )

    for column in (
        "dy_a",
        "dy_b",
    ):

        values = table[
            column
        ].to_numpy()

        assert values.dtype == np.int64

        assert values.min() >= 0

        assert values.max() < 1244

    assert (
        table["dy_a"] != table["dy_b"]
    ).all()

    if kind == "level":

        values = table[
            "csy"
        ].to_numpy()

        assert values.dtype == np.int64

        assert values.min() >= 0

        assert values.max() < 555

    for column in (
        "weight",
        "y",
        tenure_column,
    ):

        values = table[
            column
        ].to_numpy()

        assert values.dtype == np.float64

        assert np.isfinite(values).all()


@pytest.mark.parametrize(
    "spec",
    MODERN_SPECS,
    ids=[spec[0] for spec in MODERN_SPECS],
)
def test_frozen_modern_observation_weights(
    frozen_modern_tables,
    spec,
):

    name = spec[0]

    weights = frozen_modern_tables[
        name
    ]["weight"].to_numpy()

    assert np.all(weights > 0.0)

    if name.startswith("pace"):

        assert weights.min() >= 0.6

        assert weights.max() <= 1.4

    elif name == "q_contrast":

        assert weights.min() >= 1.0 / 3.0

        assert weights.max() <= 1.0

    elif name == "q1_level":

        np.testing.assert_array_equal(
            weights,
            np.ones_like(weights),
        )

    else:

        raise AssertionError(
            f"Unexpected channel: {name}"
        )


def test_frozen_modern_observation_total(
    frozen_modern_tables,
):

    assert sum(
        len(table)
        for table in frozen_modern_tables.values()
    ) == 25102


# ==========================================================
# 6. Historical ranking pack validation
# ==========================================================


@pytest.mark.parametrize(
    "spec",
    HISTORICAL_SPECS,
    ids=[spec[0] for spec in HISTORICAL_SPECS],
)
def test_frozen_historical_pack_structure(
    frozen_historical_packs,
    spec,
):

    (
        name,
        _,
        _,
        n_races,
        max_field,
        n_valid,
        n_choices,
    ) = spec

    packed = frozen_historical_packs[
        name
    ]

    assert set(packed) == {
        *PACK_ARRAY_NAMES,
        "n_races",
        "max_field",
    }

    assert packed["n_races"] == n_races

    assert packed["max_field"] == max_field

    shape = (n_races, max_field)

    for key in (
        "dy",
        "csy",
        "tenure",
        "valid",
        "choice",
    ):

        assert packed[key].shape == shape

    for key in (
        "dy",
        "csy",
        "raceId",
        "year",
    ):

        assert packed[key].dtype == np.int64

    assert packed["tenure"].dtype == np.float64

    assert np.isfinite(
        packed["tenure"]
    ).all()

    for key in (
        "valid",
        "choice",
        "candidate_mask",
    ):

        assert packed[key].dtype == np.bool_

    assert packed["raceId"].shape == (n_races,)

    assert packed["year"].shape == (n_races,)

    assert np.unique(
        packed["raceId"]
    ).size == n_races

    assert packed["valid"].sum() == n_valid

    assert packed["choice"].sum() == n_choices

    assert packed["dy"].min() >= 0

    assert packed["dy"].max() < 1244

    assert packed["csy"].min() >= 0

    assert packed["csy"].max() < 555


@pytest.mark.parametrize(
    "spec",
    HISTORICAL_SPECS,
    ids=[spec[0] for spec in HISTORICAL_SPECS],
)
def test_frozen_historical_pack_masks(
    frozen_historical_packs,
    spec,
):

    name = spec[0]

    packed = frozen_historical_packs[
        name
    ]

    valid = packed["valid"]

    choice = packed["choice"]

    max_field = packed["max_field"]

    field_sizes = valid.sum(axis=1)

    positions = np.arange(
        max_field
    )[None, :]

    expected_valid = (
        positions < field_sizes[:, None]
    )

    expected_choice = (
        positions < (field_sizes - 1)[:, None]
    )

    np.testing.assert_array_equal(
        valid,
        expected_valid,
    )

    np.testing.assert_array_equal(
        choice,
        expected_choice,
    )

    np.testing.assert_array_equal(
        packed["candidate_mask"],
        np.triu(
            np.ones(
                (max_field, max_field),
                dtype=bool,
            )
        ),
    )

    assert np.all(
        field_sizes >= 2
    )

    assert not np.any(
        choice & ~valid
    )


def test_frozen_historical_observation_totals(
    frozen_historical_packs,
):

    assert sum(
        int(packed["valid"].sum())
        for packed in frozen_historical_packs.values()
    ) == 8216

    assert sum(
        int(packed["choice"].sum())
        for packed in frozen_historical_packs.values()
    ) == 7787



# ==========================================================
# Sparse latent-state reconstruction
# ==========================================================


LATENT_OUTPUT_SHAPES = {
    "theta_raw_dy": (1244,),
    "driver_drift": (1244,),
    "raw_alpha": (1244,),
    "alpha_dy": (1244,),
    "raw_car": (555,),
    "car_csy": (555,),
}

LATENT_OUTPUT_NAMES = tuple(
    LATENT_OUTPUT_SHAPES
)

LATENT_SCALE_NAMES = (
    "sigma_driver_base",
    "sigma_driver_drift",
    "sigma_car",
)


def reconstruct_numpy_latent_states(
    point,
    operators,
    dy_to_driver,
):
    """Independent NumPy/SciPy reconstruction."""

    sigma_driver_base = np.exp(
        point["sigma_driver_base_log__"]
    )

    sigma_driver_drift = np.exp(
        point["sigma_driver_drift_log__"]
    )

    sigma_car = np.exp(
        point["sigma_car_log__"]
    )

    theta_raw_dy = (
        sigma_driver_base
        * point["theta_z"][dy_to_driver]
    )

    driver_drift = (
        operators["L_driver"]
        @ (
            sigma_driver_drift
            * point["drift_z"]
        )
    )

    raw_alpha = (
        theta_raw_dy
        + driver_drift
    )

    alpha_dy = (
        operators["P_driver"]
        @ raw_alpha
    )

    raw_car = (
        sigma_car
        * point["car_z"]
    )

    car_csy = (
        operators["P_car"]
        @ raw_car
    )

    return {
        "theta_raw_dy": theta_raw_dy,
        "driver_drift": driver_drift,
        "raw_alpha": raw_alpha,
        "alpha_dy": alpha_dy,
        "raw_car": raw_car,
        "car_csy": car_csy,
    }


def build_symbolic_latent_states(
    theta_z,
    drift_z,
    car_z,
    sigma_driver_base,
    sigma_driver_drift,
    sigma_car,
    operators,
    dy_to_driver,
):
    """Reproduce the original symbolic sparse transformations.

    The three scale arguments are already on their constrained,
    positive parameter scale.

    This helper constructs expressions only, not a PyMC model.
    """

    import pytensor.sparse as ps

    L_driver = ps.as_sparse_variable(
        operators["L_driver"]
    )

    P_driver = ps.as_sparse_variable(
        operators["P_driver"]
    )

    P_car = ps.as_sparse_variable(
        operators["P_car"]
    )

    def sparse_matvec(matrix, vector):

        return ps.structured_dot(
            matrix,
            vector[:, None],
        )[:, 0]

    theta_raw_dy = (
        sigma_driver_base
        * theta_z[dy_to_driver]
    )

    driver_drift = sparse_matvec(
        L_driver,
        sigma_driver_drift * drift_z,
    )

    raw_alpha = (
        theta_raw_dy
        + driver_drift
    )

    alpha_dy = sparse_matvec(
        P_driver,
        raw_alpha,
    )

    raw_car = (
        sigma_car
        * car_z
    )

    car_csy = sparse_matvec(
        P_car,
        raw_car,
    )

    return {
        "theta_raw_dy": theta_raw_dy,
        "driver_drift": driver_drift,
        "raw_alpha": raw_alpha,
        "alpha_dy": alpha_dy,
        "raw_car": raw_car,
        "car_csy": car_csy,
    }


# ==========================================================
# Reusable latent-state fixtures
# ==========================================================


@pytest.fixture(scope="module")
def frozen_numpy_latent_states(
    frozen_parameter_points,
    frozen_operators,
    frozen_driver_mapping,
):

    return {
        point_name: reconstruct_numpy_latent_states(
            point,
            frozen_operators,
            frozen_driver_mapping,
        )
        for point_name, point
        in frozen_parameter_points.items()
    }


@pytest.fixture(scope="module")
def frozen_symbolic_latent_evaluator(
    frozen_operators,
    frozen_driver_mapping,
):

    import pytensor
    import pytensor.tensor as pt

    theta_z = pt.dvector("theta_z")

    drift_z = pt.dvector("drift_z")

    car_z = pt.dvector("car_z")

    log_base = pt.dscalar(
        "sigma_driver_base_log__"
    )

    log_drift = pt.dscalar(
        "sigma_driver_drift_log__"
    )

    log_car = pt.dscalar(
        "sigma_car_log__"
    )

    states = build_symbolic_latent_states(
        theta_z,
        drift_z,
        car_z,
        pt.exp(log_base),
        pt.exp(log_drift),
        pt.exp(log_car),
        frozen_operators,
        frozen_driver_mapping,
    )

    assert tuple(states) == LATENT_OUTPUT_NAMES

    assert all(
        state.dtype == "float64"
        for state in states.values()
    )

    function = pytensor.function(
        [
            theta_z,
            drift_z,
            car_z,
            log_base,
            log_drift,
            log_car,
        ],
        [
            states[name]
            for name in LATENT_OUTPUT_NAMES
        ],
    )

    def evaluate(point):

        outputs = function(
            point["theta_z"],
            point["drift_z"],
            point["car_z"],
            point["sigma_driver_base_log__"],
            point["sigma_driver_drift_log__"],
            point["sigma_car_log__"],
        )

        return {
            name: np.asarray(value).copy()
            for name, value in zip(
                LATENT_OUTPUT_NAMES,
                outputs,
            )
        }

    return evaluate


@pytest.fixture(scope="module")
def frozen_pytensor_latent_states(
    frozen_parameter_points,
    frozen_symbolic_latent_evaluator,
):

    return {
        point_name: frozen_symbolic_latent_evaluator(
            point
        )
        for point_name, point
        in frozen_parameter_points.items()
    }


# ==========================================================
# 7. Latent-state output structure
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "state_name",
    LATENT_OUTPUT_NAMES,
)
def test_frozen_latent_output_structure(
    frozen_numpy_latent_states,
    frozen_pytensor_latent_states,
    point_name,
    state_name,
):

    expected_shape = LATENT_OUTPUT_SHAPES[
        state_name
    ]

    for reconstructed in (
        frozen_numpy_latent_states,
        frozen_pytensor_latent_states,
    ):

        states = reconstructed[
            point_name
        ]

        assert tuple(states) == LATENT_OUTPUT_NAMES

        value = states[state_name]

        assert value.shape == expected_shape

        assert value.dtype == np.float64

        assert np.isfinite(value).all()


# ==========================================================
# 8. Sparse reconstruction equivalence
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "state_name",
    LATENT_OUTPUT_NAMES,
)
def test_frozen_latent_backend_equivalence(
    frozen_numpy_latent_states,
    frozen_pytensor_latent_states,
    point_name,
    state_name,
):

    expected = frozen_numpy_latent_states[
        point_name
    ][state_name]

    actual = frozen_pytensor_latent_states[
        point_name
    ][state_name]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=LATENT_RECONSTRUCTION_ATOL,
        rtol=0.0,
        err_msg=(
            f"{point_name}: {state_name}"
        ),
    )


# ==========================================================
# 9. Zero-latent reference points
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    ["initial", "global_perturbation"],
)
@pytest.mark.parametrize(
    "state_name",
    LATENT_OUTPUT_NAMES,
)
def test_frozen_latent_zero_reference_points(
    frozen_numpy_latent_states,
    frozen_pytensor_latent_states,
    point_name,
    state_name,
):

    for reconstructed in (
        frozen_numpy_latent_states,
        frozen_pytensor_latent_states,
    ):

        actual = reconstructed[
            point_name
        ][state_name]

        np.testing.assert_array_equal(
            actual,
            np.zeros(
                LATENT_OUTPUT_SHAPES[state_name],
                dtype=np.float64,
            ),
        )


# ==========================================================
# 10. Non-degenerate perturbed reference points
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    [
        "latent_perturbation",
        "joint_perturbation",
        "larger_joint_perturbation",
    ],
)
@pytest.mark.parametrize(
    "state_name",
    LATENT_OUTPUT_NAMES,
)
def test_frozen_latent_nonzero_reference_points(
    frozen_numpy_latent_states,
    frozen_pytensor_latent_states,
    point_name,
    state_name,
):

    for reconstructed in (
        frozen_numpy_latent_states,
        frozen_pytensor_latent_states,
    ):

        actual = reconstructed[
            point_name
        ][state_name]

        assert np.any(
            actual != 0.0
        ), (
            f"Unexpected zero state: "
            f"{point_name}, {state_name}"
        )


# ==========================================================
# 11. Independent dense reconstruction
# ==========================================================


@pytest.fixture(scope="module")
def frozen_dense_operators(
    frozen_operators,
):

    return {
        name: matrix.toarray()
        for name, matrix
        in frozen_operators.items()
    }


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_latent_dense_reconstruction(
    frozen_parameter_points,
    frozen_driver_mapping,
    frozen_dense_operators,
    frozen_numpy_latent_states,
    frozen_pytensor_latent_states,
    point_name,
):

    point = frozen_parameter_points[
        point_name
    ]

    # Independently reconstruct the full state using dense
    # matrix multiplication rather than CSR operations.

    theta = (
        np.exp(point["sigma_driver_base_log__"])
        * point["theta_z"][frozen_driver_mapping]
    )

    drift = (
        frozen_dense_operators["L_driver"]
        @ (
            np.exp(
                point["sigma_driver_drift_log__"]
            )
            * point["drift_z"]
        )
    )

    raw_alpha = theta + drift

    alpha = (
        frozen_dense_operators["P_driver"]
        @ raw_alpha
    )

    raw_car = (
        np.exp(point["sigma_car_log__"])
        * point["car_z"]
    )

    car = (
        frozen_dense_operators["P_car"]
        @ raw_car
    )

    expected = {
        "theta_raw_dy": theta,
        "driver_drift": drift,
        "raw_alpha": raw_alpha,
        "alpha_dy": alpha,
        "raw_car": raw_car,
        "car_csy": car,
    }

    for reconstructed in (
        frozen_numpy_latent_states,
        frozen_pytensor_latent_states,
    ):

        for state_name in LATENT_OUTPUT_NAMES:

            np.testing.assert_allclose(
                reconstructed[point_name][state_name],
                expected[state_name],
                atol=LATENT_RECONSTRUCTION_ATOL,
                rtol=0.0,
                err_msg=(
                    f"Dense reference: "
                    f"{point_name}, {state_name}"
                ),
            )


# ==========================================================
# 12. Latent parameter scaling
# ==========================================================


@pytest.mark.parametrize(
    "scale_name",
    LATENT_SCALE_NAMES,
)
@pytest.mark.parametrize(
    "factor",
    [0.25, 2.0, 4.0],
)
def test_frozen_latent_scale_linearity(
    frozen_parameter_points,
    frozen_operators,
    frozen_driver_mapping,
    frozen_symbolic_latent_evaluator,
    scale_name,
    factor,
):

    point = frozen_parameter_points[
        "joint_perturbation"
    ]

    modified = {
        key: value.copy()
        for key, value in point.items()
    }

    log_name = f"{scale_name}_log__"

    modified[log_name] = np.asarray(
        modified[log_name] + np.log(factor),
        dtype=np.float64,
    )

    baseline = reconstruct_numpy_latent_states(
        point,
        frozen_operators,
        frozen_driver_mapping,
    )

    expected = {
        name: value.copy()
        for name, value in baseline.items()
    }

    if scale_name == "sigma_driver_base":

        expected["theta_raw_dy"] *= factor

    elif scale_name == "sigma_driver_drift":

        expected["driver_drift"] *= factor

    elif scale_name == "sigma_car":

        expected["raw_car"] *= factor

        expected["car_csy"] *= factor

    else:

        raise AssertionError(
            f"Unexpected scale: {scale_name}"
        )

    expected["raw_alpha"] = (
        expected["theta_raw_dy"]
        + expected["driver_drift"]
    )

    expected["alpha_dy"] = (
        frozen_operators["P_driver"]
        @ expected["raw_alpha"]
    )

    numpy_actual = reconstruct_numpy_latent_states(
        modified,
        frozen_operators,
        frozen_driver_mapping,
    )

    pytensor_actual = (
        frozen_symbolic_latent_evaluator(
            modified
        )
    )

    for actual in (
        numpy_actual,
        pytensor_actual,
    ):

        for state_name in LATENT_OUTPUT_NAMES:

            np.testing.assert_allclose(
                actual[state_name],
                expected[state_name],
                atol=LATENT_RECONSTRUCTION_ATOL,
                rtol=0.0,
                err_msg=(
                    f"{scale_name}, factor={factor}, "
                    f"{state_name}"
                ),
            )


# ==========================================================
# 13. Driver and constructor isolation
# ==========================================================


@pytest.mark.parametrize(
    "parameter_name",
    tuple(LATENT_PARAMETER_SHAPES),
)
def test_frozen_latent_parameter_isolation(
    frozen_parameter_points,
    frozen_symbolic_latent_evaluator,
    parameter_name,
):

    point = frozen_parameter_points[
        "joint_perturbation"
    ]

    modified = {
        key: value.copy()
        for key, value in point.items()
    }

    modified[parameter_name] *= 2.0

    baseline = frozen_symbolic_latent_evaluator(
        point
    )

    actual = frozen_symbolic_latent_evaluator(
        modified
    )

    if parameter_name == "theta_z":

        unchanged = (
            "driver_drift",
            "raw_car",
            "car_csy",
        )

        affected = (
            "theta_raw_dy",
            "raw_alpha",
            "alpha_dy",
        )

    elif parameter_name == "drift_z":

        unchanged = (
            "theta_raw_dy",
            "raw_car",
            "car_csy",
        )

        affected = (
            "driver_drift",
            "raw_alpha",
            "alpha_dy",
        )

    elif parameter_name == "car_z":

        unchanged = (
            "theta_raw_dy",
            "driver_drift",
            "raw_alpha",
            "alpha_dy",
        )

        affected = (
            "raw_car",
            "car_csy",
        )

    else:

        raise AssertionError(
            f"Unexpected parameter: {parameter_name}"
        )

    for state_name in unchanged:

        np.testing.assert_array_equal(
            actual[state_name],
            baseline[state_name],
        )

    for state_name in affected:

        assert not np.array_equal(
            actual[state_name],
            baseline[state_name],
        )


# ==========================================================
# 14. Input immutability
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_latent_inputs_unchanged(
    frozen_parameter_points,
    frozen_operators,
    frozen_driver_mapping,
    frozen_symbolic_latent_evaluator,
    point_name,
):

    point = frozen_parameter_points[
        point_name
    ]

    point_before = {
        key: value.copy()
        for key, value in point.items()
    }

    mapping_before = (
        frozen_driver_mapping.copy()
    )

    operators_before = {
        name: {
            "data": matrix.data.copy(),
            "indices": matrix.indices.copy(),
            "indptr": matrix.indptr.copy(),
            "shape": matrix.shape,
        }
        for name, matrix
        in frozen_operators.items()
    }

    reconstruct_numpy_latent_states(
        point,
        frozen_operators,
        frozen_driver_mapping,
    )

    frozen_symbolic_latent_evaluator(
        point
    )

    for key, value in point.items():

        np.testing.assert_array_equal(
            value,
            point_before[key],
        )

    np.testing.assert_array_equal(
        frozen_driver_mapping,
        mapping_before,
    )

    for name, matrix in frozen_operators.items():

        expected = operators_before[name]

        assert matrix.shape == expected["shape"]

        for attribute in (
            "data",
            "indices",
            "indptr",
        ):

            np.testing.assert_array_equal(
                getattr(matrix, attribute),
                expected[attribute],
            )


# ==========================================================
# 15. Deterministic repeatability
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_latent_repeatability(
    frozen_parameter_points,
    frozen_operators,
    frozen_driver_mapping,
    frozen_symbolic_latent_evaluator,
    point_name,
):

    point = frozen_parameter_points[
        point_name
    ]

    numpy_baseline = reconstruct_numpy_latent_states(
        point,
        frozen_operators,
        frozen_driver_mapping,
    )

    pytensor_baseline = (
        frozen_symbolic_latent_evaluator(
            point
        )
    )

    for _ in range(3):

        numpy_actual = reconstruct_numpy_latent_states(
            point,
            frozen_operators,
            frozen_driver_mapping,
        )

        pytensor_actual = (
            frozen_symbolic_latent_evaluator(
                point
            )
        )

        for state_name in LATENT_OUTPUT_NAMES:

            np.testing.assert_array_equal(
                numpy_actual[state_name],
                numpy_baseline[state_name],
            )

            np.testing.assert_array_equal(
                pytensor_actual[state_name],
                pytensor_baseline[state_name],
            )


# ==========================================================
# 16. Aggregate reconstruction error
# ==========================================================


def test_frozen_latent_aggregate_error(
    frozen_numpy_latent_states,
    frozen_pytensor_latent_states,
):

    maximum_error = 0.0

    compared_elements = 0

    print("\nFrozen latent-state reconstruction:")

    for point_name in REFERENCE_POINTS:

        print(f"\n  {point_name}")

        for state_name in LATENT_OUTPUT_NAMES:

            expected = frozen_numpy_latent_states[
                point_name
            ][state_name]

            actual = frozen_pytensor_latent_states[
                point_name
            ][state_name]

            error = float(
                np.max(
                    np.abs(actual - expected)
                )
            )

            maximum_error = max(
                maximum_error,
                error,
            )

            compared_elements += actual.size

            print(
                f"    {state_name:20s} "
                f"n={actual.size:4d} "
                f"max_abs_error={error:.16e}"
            )

    expected_elements = (
        len(REFERENCE_POINTS)
        * sum(
            shape[0]
            for shape
            in LATENT_OUTPUT_SHAPES.values()
        )
    )

    assert compared_elements == expected_elements

    assert compared_elements == 30430

    assert maximum_error <= LATENT_RECONSTRUCTION_ATOL

    print(
        f"\nCompared elements: "
        f"{compared_elements:,}"
    )

    print(
        f"Maximum absolute error: "
        f"{maximum_error:.16e}"
    )

    print(
        f"Absolute tolerance: "
        f"{LATENT_RECONSTRUCTION_ATOL:.1e}"
    )

    print("Relative tolerance: 0")
    print("Joint model construction: NO")
    print("Posterior sampling: NO")
    print("LATENT RECONSTRUCTION: PASS")



# ==========================================================
# Frozen likelihood component regression
# ==========================================================


TRANSFORMED_PARAMETER_NAMES = tuple(
    TRANSFORMED_PARAMETER_SHAPES
)


def build_frozen_likelihood_graph(
    operators,
    dy_to_driver,
    modern_tables,
    historical_packs,
    cfg,
):
    """Construct the six production likelihood expressions.

    This constructs symbolic expressions only.

    No joint PyMC model, prior distributions or posterior
    sampling are involved.
    """

    import pymc as pm
    import pytensor.tensor as pt

    from pantheon.model.likelihoods import (
        plackett_luce_logp_vectorized,
        student_t_contrast_mean,
        student_t_level_mean,
        student_t_fixed_scale,
        student_t_observation_scale,
    )

    inputs = {}

    for name in TRANSFORMED_PARAMETER_NAMES:

        shape = TRANSFORMED_PARAMETER_SHAPES[name]

        if shape == ():

            inputs[name] = pt.dscalar(name)

        else:

            inputs[name] = pt.dvector(name)

    positive = {
        name: pt.exp(
            inputs[f"{name}_log__"]
        )
        for name in POSITIVE_PARAMETER_NAMES
    }

    states = build_symbolic_latent_states(
        inputs["theta_z"],
        inputs["drift_z"],
        inputs["car_z"],
        positive["sigma_driver_base"],
        positive["sigma_driver_drift"],
        positive["sigma_car"],
        operators,
        dy_to_driver,
    )

    alpha_dy = states["alpha_dy"]

    car_csy = states["car_csy"]

    gamma_tenure = positive["gamma_tenure"]

    components = {}

    # ------------------------------------------------------
    # Modern Student-t likelihoods
    # ------------------------------------------------------

    for spec in MODERN_SPECS:

        (
            table_name,
            component_name,
            sigma_name,
            kind,
            expected_rows,
        ) = spec

        table = modern_tables[table_name]

        assert len(table) == expected_rows

        dy_a = table["dy_a"].to_numpy(
            dtype=np.int64
        )

        dy_b = table["dy_b"].to_numpy(
            dtype=np.int64
        )

        weights = table["weight"].to_numpy(
            dtype=np.float64
        )

        y = table["y"].to_numpy(
            dtype=np.float64
        )

        if kind == "contrast":

            tenure_diff = table[
                "tenure_diff"
            ].to_numpy(
                dtype=np.float64
            )

            mean = student_t_contrast_mean(
                alpha_dy,
                dy_a,
                dy_b,
                gamma_tenure,
                tenure_diff,
            )

        elif kind == "level":

            csy = table["csy"].to_numpy(
                dtype=np.int64
            )

            tenure_mean = table[
                "tenure_mean"
            ].to_numpy(
                dtype=np.float64
            )

            mean = student_t_level_mean(
                alpha_dy,
                car_csy,
                dy_a,
                dy_b,
                csy,
                gamma_tenure,
                tenure_mean,
            )

        else:

            raise AssertionError(
                f"Unknown likelihood kind: {kind}"
            )

        fixed_scale = student_t_fixed_scale(
            weights
        )

        scale = student_t_observation_scale(
            positive[sigma_name],
            fixed_scale,
        )

        distribution = pm.StudentT.dist(
            nu=cfg.student_t_nu,
            mu=mean,
            sigma=scale,
        )

        components[component_name] = pt.sum(
            pm.logp(
                distribution,
                y,
            )
        )

    # ------------------------------------------------------
    # Historical Plackett-Luce likelihoods
    # ------------------------------------------------------

    for spec in HISTORICAL_SPECS:

        (
            pack_name,
            component_name,
            temperature_name,
            _,
            _,
            _,
            _,
        ) = spec

        packed = historical_packs[
            pack_name
        ]

        components[component_name] = (
            plackett_luce_logp_vectorized(
                packed,
                alpha_dy,
                car_csy,
                gamma_tenure,
                positive[temperature_name],
            )
        )

    assert tuple(inputs) == (
        TRANSFORMED_PARAMETER_NAMES
    )

    assert tuple(components) == (
        LIKELIHOOD_COMPONENT_NAMES
    )

    assert all(
        expression.ndim == 0
        for expression in components.values()
    )

    assert all(
        expression.dtype == "float64"
        for expression in components.values()
    )

    total = pt.sum(
        pt.stack(
            list(components.values())
        )
    )

    assert total.ndim == 0

    assert total.dtype == "float64"

    return inputs, components, total


# ==========================================================
# Reusable symbolic likelihood fixtures
# ==========================================================


@pytest.fixture(scope="module")
def frozen_likelihood_graph(
    frozen_operators,
    frozen_driver_mapping,
    frozen_modern_tables,
    frozen_historical_packs,
    frozen_config,
):

    return build_frozen_likelihood_graph(
        frozen_operators,
        frozen_driver_mapping,
        frozen_modern_tables,
        frozen_historical_packs,
        frozen_config,
    )


@pytest.fixture(scope="module")
def frozen_likelihood_evaluator(
    frozen_likelihood_graph,
):

    import pytensor

    inputs, components, total = (
        frozen_likelihood_graph
    )

    output_names = (
        *LIKELIHOOD_COMPONENT_NAMES,
        "combined_likelihood",
    )

    function = pytensor.function(
        list(inputs.values()),
        [
            *components.values(),
            total,
        ],
    )

    def evaluate(point):

        arguments = [
            point[name]
            for name in inputs
        ]

        outputs = function(
            *arguments
        )

        assert len(outputs) == len(
            output_names
        )

        return {
            name: np.asarray(value).copy()
            for name, value in zip(
                output_names,
                outputs,
            )
        }

    return evaluate


@pytest.fixture(scope="module")
def frozen_likelihood_results(
    frozen_parameter_points,
    frozen_likelihood_evaluator,
):

    return {
        point_name: frozen_likelihood_evaluator(
            frozen_parameter_points[point_name]
        )
        for point_name in REFERENCE_POINTS
    }


def frozen_reference_likelihood_total(
    frozen_logp_table,
    point_name,
):
    """Sum only the six frozen likelihood components."""

    return float(
        frozen_logp_table.loc[
            point_name,
            list(LIKELIHOOD_COMPONENT_NAMES),
        ].sum()
    )


# ==========================================================
# 17. Symbolic graph structure
# ==========================================================


def test_frozen_component_graph_structure(
    frozen_likelihood_graph,
):

    inputs, components, total = (
        frozen_likelihood_graph
    )

    assert tuple(inputs) == (
        TRANSFORMED_PARAMETER_NAMES
    )

    assert len(inputs) == 13

    for name, variable in inputs.items():

        expected_shape = (
            TRANSFORMED_PARAMETER_SHAPES[name]
        )

        assert variable.name == name

        assert variable.ndim == len(
            expected_shape
        )

        assert variable.dtype == "float64"

    assert tuple(components) == (
        LIKELIHOOD_COMPONENT_NAMES
    )

    assert len(components) == 6

    for expression in components.values():

        assert expression.ndim == 0

        assert expression.dtype == "float64"

    assert total.ndim == 0

    assert total.dtype == "float64"


# ==========================================================
# 18. Evaluated likelihood output structure
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "component_name",
    (
        *LIKELIHOOD_COMPONENT_NAMES,
        "combined_likelihood",
    ),
)
def test_frozen_component_output_structure(
    frozen_likelihood_results,
    point_name,
    component_name,
):

    value = frozen_likelihood_results[
        point_name
    ][component_name]

    assert value.shape == ()

    assert value.dtype == np.float64

    assert np.isfinite(value)


# ==========================================================
# 19. Direct frozen notebook component equivalence
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "component_name",
    LIKELIHOOD_COMPONENT_NAMES,
)
def test_frozen_component_notebook_equivalence(
    frozen_likelihood_results,
    frozen_logp_table,
    point_name,
    component_name,
):

    actual = frozen_likelihood_results[
        point_name
    ][component_name]

    expected = frozen_logp_table.loc[
        point_name,
        component_name,
    ]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
        err_msg=(
            f"{point_name}: "
            f"{component_name}"
        ),
    )


# ==========================================================
# 20. Combined likelihood equivalence
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_component_combined_equivalence(
    frozen_likelihood_results,
    frozen_logp_table,
    point_name,
):

    actual = frozen_likelihood_results[
        point_name
    ]["combined_likelihood"]

    expected = frozen_reference_likelihood_total(
        frozen_logp_table,
        point_name,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
        err_msg=(
            f"{point_name}: "
            "combined likelihood"
        ),
    )


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_component_internal_sum(
    frozen_likelihood_results,
    point_name,
):

    results = frozen_likelihood_results[
        point_name
    ]

    expected = np.sum(
        [
            results[name]
            for name in LIKELIHOOD_COMPONENT_NAMES
        ],
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        results["combined_likelihood"],
        expected,
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
    )


# ==========================================================
# 21. Separation of priors and likelihoods
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_component_prior_separation(
    frozen_likelihood_results,
    frozen_logp_table,
    point_name,
):

    frozen_row = frozen_logp_table.loc[
        point_name
    ]

    frozen_prior_total = float(
        frozen_row[
            list(PRIOR_COMPONENT_NAMES)
        ].sum()
    )

    actual_likelihood_total = float(
        frozen_likelihood_results[
            point_name
        ]["combined_likelihood"]
    )

    reconstructed_total = (
        frozen_prior_total
        + actual_likelihood_total
    )

    np.testing.assert_allclose(
        reconstructed_total,
        frozen_row["total_logp"],
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
    )


# ==========================================================
# 22. Likelihood input immutability
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_component_parameters_unchanged(
    frozen_parameter_points,
    frozen_likelihood_evaluator,
    point_name,
):

    point = frozen_parameter_points[
        point_name
    ]

    before = {
        name: value.copy()
        for name, value in point.items()
    }

    frozen_likelihood_evaluator(
        point
    )

    assert tuple(point) == tuple(before)

    for name in point:

        np.testing.assert_array_equal(
            point[name],
            before[name],
        )


def test_frozen_component_observations_unchanged(
    frozen_parameter_points,
    frozen_likelihood_evaluator,
    frozen_modern_tables,
    frozen_historical_packs,
):

    modern_before = {
        name: table.copy(deep=True)
        for name, table in frozen_modern_tables.items()
    }

    historical_before = {
        name: {
            key: (
                value.copy()
                if isinstance(value, np.ndarray)
                else value
            )
            for key, value in packed.items()
        }
        for name, packed in frozen_historical_packs.items()
    }

    for point_name in REFERENCE_POINTS:

        frozen_likelihood_evaluator(
            frozen_parameter_points[point_name]
        )

    for name, table in frozen_modern_tables.items():

        pd.testing.assert_frame_equal(
            table,
            modern_before[name],
            check_exact=True,
            check_dtype=True,
        )

    for name, packed in frozen_historical_packs.items():

        expected = historical_before[name]

        assert tuple(packed) == tuple(expected)

        for key, value in packed.items():

            if isinstance(value, np.ndarray):

                np.testing.assert_array_equal(
                    value,
                    expected[key],
                )

            else:

                assert value == expected[key]


# ==========================================================
# 23. Deterministic repeatability
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_component_repeatability(
    frozen_parameter_points,
    frozen_likelihood_evaluator,
    point_name,
):

    point = frozen_parameter_points[
        point_name
    ]

    baseline = frozen_likelihood_evaluator(
        point
    )

    for _ in range(3):

        actual = frozen_likelihood_evaluator(
            point
        )

        assert tuple(actual) == tuple(baseline)

        for name in baseline:

            np.testing.assert_array_equal(
                actual[name],
                baseline[name],
            )


# ==========================================================
# 24. Aggregate frozen likelihood numerical audit
# ==========================================================


def test_frozen_component_aggregate_error(
    frozen_likelihood_results,
    frozen_logp_table,
):

    component_errors = []

    combined_errors = []

    print("\nFrozen Round 21 likelihood regression")

    for point_name in REFERENCE_POINTS:

        print(f"\n  {point_name}")

        results = frozen_likelihood_results[
            point_name
        ]

        for component_name in LIKELIHOOD_COMPONENT_NAMES:

            actual = float(
                results[component_name]
            )

            expected = float(
                frozen_logp_table.loc[
                    point_name,
                    component_name,
                ]
            )

            error = abs(
                actual - expected
            )

            component_errors.append(error)

            print(
                f"    {component_name:24s} "
                f"actual={actual: .12f} "
                f"frozen={expected: .12f} "
                f"abs_error={error:.16e}"
            )

        actual_total = float(
            results["combined_likelihood"]
        )

        expected_total = (
            frozen_reference_likelihood_total(
                frozen_logp_table,
                point_name,
            )
        )

        total_error = abs(
            actual_total - expected_total
        )

        combined_errors.append(
            total_error
        )

        print(
            f"    {'combined_likelihood':24s} "
            f"actual={actual_total: .12f} "
            f"frozen={expected_total: .12f} "
            f"abs_error={total_error:.16e}"
        )

    assert len(component_errors) == 30

    assert len(combined_errors) == 5

    assert np.isfinite(
        component_errors
    ).all()

    assert np.isfinite(
        combined_errors
    ).all()

    max_component_error = max(
        component_errors
    )

    max_combined_error = max(
        combined_errors
    )

    assert max_component_error <= (
        FROZEN_VALUE_ATOL
    )

    assert max_combined_error <= (
        FROZEN_VALUE_ATOL
    )

    print("\nNumerical acceptance summary")

    print(
        f"  Individual component comparisons: "
        f"{len(component_errors)}"
    )

    print(
        f"  Combined likelihood comparisons: "
        f"{len(combined_errors)}"
    )

    print(
        f"  Maximum component error: "
        f"{max_component_error:.16e}"
    )

    print(
        f"  Maximum combined error: "
        f"{max_combined_error:.16e}"
    )

    print(
        f"  Absolute tolerance: "
        f"{FROZEN_VALUE_ATOL:.1e}"
    )

    print("  Relative tolerance: 0")
    print("  Frozen reference corrections: NONE")
    print("  Student-t degrees of freedom: integer 4")
    print("  Prior evaluations: NONE")
    print("  Joint model construction: NO")
    print("  Posterior sampling: NO")
    print("\nFROZEN LIKELIHOOD EQUIVALENCE: PASS")



# ==========================================================
# Independent likelihood references and backend gradients
# ==========================================================


FROZEN_GRADIENT_ATOL = 1e-8

FROZEN_GRADIENT_RTOL = 0.0

FROZEN_OUTPUT_NAMES = (
    *LIKELIHOOD_COMPONENT_NAMES,
    "combined_likelihood",
)

FROZEN_BACKEND_NAMES = (
    "default",
    "symbolic_jax",
    "native_jax",
)

FROZEN_BACKEND_PAIRS = (
    ("default", "symbolic_jax"),
    ("default", "native_jax"),
    ("symbolic_jax", "native_jax"),
)


# ==========================================================
# Independent NumPy/SciPy likelihood reference
# ==========================================================


def frozen_integer_nu_offset(nu):
    """Reproduce the established integer-nu normalisation offset.

    This adjustment belongs exclusively to the independent
    SciPy reference. It must not modify the frozen notebook
    values or the production likelihood expressions.
    """

    from scipy.special import gammaln

    nu = float(nu)

    upper = float(
        gammaln((nu + 1.0) / 2.0)
    )

    lower = float(
        gammaln(nu / 2.0)
    )

    return (
        float(np.float32(upper))
        - upper
        - float(np.float32(lower))
        + lower
    )


def independent_frozen_likelihood_reference(
    point,
    operators,
    dy_to_driver,
    modern_tables,
    historical_packs,
    cfg,
):

    from scipy.special import logsumexp
    from scipy.stats import t

    states = reconstruct_numpy_latent_states(
        point,
        operators,
        dy_to_driver,
    )

    alpha = states["alpha_dy"]

    car = states["car_csy"]

    positive = {
        name: float(
            np.exp(point[f"{name}_log__"])
        )
        for name in POSITIVE_PARAMETER_NAMES
    }

    gamma = positive["gamma_tenure"]

    assert type(cfg.student_t_nu) is int

    assert cfg.student_t_nu == 4

    nu = float(cfg.student_t_nu)

    offset = frozen_integer_nu_offset(nu)

    results = {}

    # ------------------------------------------------------
    # Independent Student-t calculations
    # ------------------------------------------------------

    for spec in MODERN_SPECS:

        (
            table_name,
            component_name,
            sigma_name,
            kind,
            expected_rows,
        ) = spec

        table = modern_tables[table_name]

        assert len(table) == expected_rows

        dy_a = table["dy_a"].to_numpy(
            dtype=np.int64
        )

        dy_b = table["dy_b"].to_numpy(
            dtype=np.int64
        )

        if kind == "contrast":

            tenure = table[
                "tenure_diff"
            ].to_numpy(dtype=np.float64)

            mean = (
                alpha[dy_a]
                - alpha[dy_b]
                + gamma * tenure
            )

        elif kind == "level":

            csy = table["csy"].to_numpy(
                dtype=np.int64
            )

            tenure = table[
                "tenure_mean"
            ].to_numpy(dtype=np.float64)

            mean = (
                0.5 * (
                    alpha[dy_a]
                    + alpha[dy_b]
                )
                + car[csy]
                + gamma * tenure
            )

        else:

            raise AssertionError(
                f"Unexpected likelihood kind: {kind}"
            )

        weight = table["weight"].to_numpy(
            dtype=np.float64
        )

        y = table["y"].to_numpy(
            dtype=np.float64
        )

        scale = (
            positive[sigma_name]
            / np.sqrt(weight)
        )

        densities = t.logpdf(
            y,
            df=nu,
            loc=mean,
            scale=scale,
        )

        assert densities.shape == (
            expected_rows,
        )

        assert np.isfinite(densities).all()

        results[component_name] = np.asarray(
            np.sum(densities, dtype=np.float64)
            + expected_rows * offset,
            dtype=np.float64,
        )

    # ------------------------------------------------------
    # Independent sequential Plackett-Luce calculations
    # ------------------------------------------------------

    for spec in HISTORICAL_SPECS:

        (
            pack_name,
            component_name,
            temperature_name,
            _,
            _,
            _,
            _,
        ) = spec

        packed = historical_packs[pack_name]

        temperature = positive[
            temperature_name
        ]

        total = 0.0

        n_choices = 0

        for race in range(
            int(packed["n_races"])
        ):

            valid = packed["valid"][race]

            n = int(np.sum(valid))

            assert n >= 2

            assert valid[:n].all()

            assert not valid[n:].any()

            dy = packed["dy"][race, :n]

            csy = packed["csy"][race, :n]

            tenure = packed["tenure"][race, :n]

            score = (
                alpha[dy]
                + car[csy]
                + gamma * tenure
            ) / temperature

            for choice in range(n - 1):

                total += float(
                    score[choice]
                    - logsumexp(score[choice:])
                )

                n_choices += 1

        assert n_choices == int(
            np.sum(packed["choice"])
        )

        results[component_name] = np.asarray(
            total,
            dtype=np.float64,
        )

    assert tuple(results) == (
        LIKELIHOOD_COMPONENT_NAMES
    )

    results["combined_likelihood"] = np.asarray(
        np.sum(
            list(results.values()),
            dtype=np.float64,
        ),
        dtype=np.float64,
    )

    return results


@pytest.fixture(scope="module")
def frozen_independent_likelihood_results(
    frozen_parameter_points,
    frozen_operators,
    frozen_driver_mapping,
    frozen_modern_tables,
    frozen_historical_packs,
    frozen_config,
):

    return {
        point_name: independent_frozen_likelihood_reference(
            frozen_parameter_points[point_name],
            frozen_operators,
            frozen_driver_mapping,
            frozen_modern_tables,
            frozen_historical_packs,
            frozen_config,
        )
        for point_name in REFERENCE_POINTS
    }


# ==========================================================
# Default PyTensor gradient evaluation
# ==========================================================


def build_frozen_gradient_expressions(
    frozen_likelihood_graph,
):

    import pytensor.tensor as pt

    inputs, components, total = (
        frozen_likelihood_graph
    )

    gradients = pt.grad(
        total,
        list(inputs.values()),
    )

    assert len(gradients) == 13

    for name, gradient in zip(
        inputs,
        gradients,
    ):

        assert gradient.dtype == "float64"

        assert gradient.ndim == len(
            TRANSFORMED_PARAMETER_SHAPES[name]
        )

    return gradients


def unpack_frozen_backend_outputs(outputs):

    n_values = len(FROZEN_OUTPUT_NAMES)

    assert len(outputs) == (
        n_values
        + len(TRANSFORMED_PARAMETER_NAMES)
    )

    values = {
        name: np.asarray(value).copy()
        for name, value in zip(
            FROZEN_OUTPUT_NAMES,
            outputs[:n_values],
        )
    }

    gradients = {
        name: np.asarray(value).copy()
        for name, value in zip(
            TRANSFORMED_PARAMETER_NAMES,
            outputs[n_values:],
        )
    }

    return {
        "values": values,
        "gradients": gradients,
    }


@pytest.fixture(scope="module")
def frozen_default_gradient_evaluator(
    frozen_likelihood_graph,
):

    import pytensor

    inputs, components, total = (
        frozen_likelihood_graph
    )

    gradients = build_frozen_gradient_expressions(
        frozen_likelihood_graph
    )

    function = pytensor.function(
        list(inputs.values()),
        [
            *components.values(),
            total,
            *gradients,
        ],
    )

    def evaluate(point):

        outputs = function(
            *[
                point[name]
                for name in inputs
            ]
        )

        return unpack_frozen_backend_outputs(
            outputs
        )

    return evaluate


@pytest.fixture(scope="module")
def frozen_default_gradient_results(
    frozen_parameter_points,
    frozen_default_gradient_evaluator,
):

    return {
        point_name: frozen_default_gradient_evaluator(
            frozen_parameter_points[point_name]
        )
        for point_name in REFERENCE_POINTS
    }


# ==========================================================
# Optional JAX compilation paths
# ==========================================================


@pytest.fixture(scope="module")
def frozen_jax_backend():

    jax = pytest.importorskip("jax")

    pytest.importorskip("jaxlib")

    import jax.numpy as jnp

    from pytensor.link.jax.dispatch import (
        jax_funcify,
    )

    previous_x64 = bool(
        jax.config.jax_enable_x64
    )

    jax.config.update(
        "jax_enable_x64",
        True,
    )

    try:

        assert jax.config.jax_enable_x64

        yield jax, jnp, jax_funcify

    finally:

        jax.config.update(
            "jax_enable_x64",
            previous_x64,
        )


@pytest.fixture(scope="module")
def frozen_symbolic_jax_evaluator(
    frozen_likelihood_graph,
    frozen_jax_backend,
):

    import pytensor

    inputs, components, total = (
        frozen_likelihood_graph
    )

    gradients = build_frozen_gradient_expressions(
        frozen_likelihood_graph
    )

    function = pytensor.function(
        list(inputs.values()),
        [
            *components.values(),
            total,
            *gradients,
        ],
        mode="JAX",
    )

    def evaluate(point):

        outputs = function(
            *[
                point[name]
                for name in inputs
            ]
        )

        return unpack_frozen_backend_outputs(
            outputs
        )

    return evaluate


@pytest.fixture(scope="module")
def frozen_native_jax_evaluator(
    frozen_likelihood_graph,
    frozen_jax_backend,
):

    import pytensor

    jax, jnp, jax_funcify = (
        frozen_jax_backend
    )

    inputs, components, total = (
        frozen_likelihood_graph
    )

    # Convert the value graph, not its symbolic gradients.

    value_function = pytensor.function(
        list(inputs.values()),
        [
            *components.values(),
            total,
        ],
    )

    converted_values = jax_funcify(
        value_function.maker.fgraph
    )

    scalar_function = pytensor.function(
        list(inputs.values()),
        total,
    )

    converted_scalar = jax_funcify(
        scalar_function.maker.fgraph
    )

    def scalar_logp(*arguments):

        value = converted_scalar(
            *arguments
        )

        if isinstance(value, (tuple, list)):

            assert len(value) == 1

            return value[0]

        return value

    value_and_grad = jax.jit(
        jax.value_and_grad(
            scalar_logp,
            argnums=tuple(
                range(len(inputs))
            ),
        )
    )

    compiled_values = jax.jit(
        converted_values
    )

    def evaluate(point):

        arguments = tuple(
            jnp.asarray(
                point[name],
                dtype=jnp.float64,
            )
            for name in inputs
        )

        values = compiled_values(
            *arguments
        )

        scalar_value, gradients = (
            value_and_grad(*arguments)
        )

        assert len(values) == len(
            FROZEN_OUTPUT_NAMES
        )

        np.testing.assert_allclose(
            np.asarray(scalar_value),
            np.asarray(values[-1]),
            atol=FROZEN_VALUE_ATOL,
            rtol=FROZEN_VALUE_RTOL,
        )

        return unpack_frozen_backend_outputs(
            [
                *values,
                *gradients,
            ]
        )

    return evaluate


@pytest.fixture(scope="module")
def frozen_all_backend_evaluators(
    frozen_default_gradient_evaluator,
    frozen_symbolic_jax_evaluator,
    frozen_native_jax_evaluator,
):

    return {
        "default": frozen_default_gradient_evaluator,
        "symbolic_jax": frozen_symbolic_jax_evaluator,
        "native_jax": frozen_native_jax_evaluator,
    }


@pytest.fixture(scope="module")
def frozen_all_backend_results(
    frozen_parameter_points,
    frozen_all_backend_evaluators,
):

    return {
        backend_name: {
            point_name: evaluator(
                frozen_parameter_points[point_name]
            )
            for point_name in REFERENCE_POINTS
        }
        for backend_name, evaluator
        in frozen_all_backend_evaluators.items()
    }


# ==========================================================
# 25. Independent numerical reference validation
# ==========================================================


def test_frozen_backend_integer_nu_offset():

    actual = frozen_integer_nu_offset(4)

    expected = -5.61725332914875253e-10

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-15,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "component_name",
    FROZEN_OUTPUT_NAMES,
)
def test_frozen_backend_independent_reference(
    frozen_independent_likelihood_results,
    frozen_likelihood_results,
    point_name,
    component_name,
):

    actual = frozen_likelihood_results[
        point_name
    ][component_name]

    expected = frozen_independent_likelihood_results[
        point_name
    ][component_name]

    assert expected.shape == ()

    assert expected.dtype == np.float64

    assert np.isfinite(expected)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
    )


# ==========================================================
# 26. Default PyTensor gradient validation
# ==========================================================


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "parameter_name",
    TRANSFORMED_PARAMETER_NAMES,
)
def test_frozen_backend_default_gradient_structure(
    frozen_default_gradient_results,
    point_name,
    parameter_name,
):

    gradient = frozen_default_gradient_results[
        point_name
    ]["gradients"][parameter_name]

    assert gradient.shape == (
        TRANSFORMED_PARAMETER_SHAPES[
            parameter_name
        ]
    )

    assert gradient.dtype == np.float64

    assert np.isfinite(gradient).all()


@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "component_name",
    FROZEN_OUTPUT_NAMES,
)
def test_frozen_backend_default_value_preservation(
    frozen_default_gradient_results,
    frozen_likelihood_results,
    point_name,
    component_name,
):

    actual = frozen_default_gradient_results[
        point_name
    ]["values"][component_name]

    expected = frozen_likelihood_results[
        point_name
    ][component_name]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
    )


@pytest.mark.parametrize(
    "point_name",
    ["initial", "global_perturbation"],
)
@pytest.mark.parametrize(
    "parameter_name",
    [
        "sigma_driver_base_log__",
        "sigma_driver_drift_log__",
        "sigma_car_log__",
    ],
)
def test_frozen_backend_zero_latent_scale_gradients(
    frozen_default_gradient_results,
    point_name,
    parameter_name,
):

    gradient = frozen_default_gradient_results[
        point_name
    ]["gradients"][parameter_name]

    np.testing.assert_array_equal(
        gradient,
        np.asarray(0.0, dtype=np.float64),
    )


# ==========================================================
# 27. JAX value and gradient structure
# ==========================================================


@pytest.mark.parametrize(
    "backend_name",
    FROZEN_BACKEND_NAMES,
)
@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "parameter_name",
    TRANSFORMED_PARAMETER_NAMES,
)
def test_frozen_backend_gradient_structure(
    frozen_all_backend_results,
    backend_name,
    point_name,
    parameter_name,
):

    gradient = frozen_all_backend_results[
        backend_name
    ][point_name]["gradients"][parameter_name]

    assert gradient.shape == (
        TRANSFORMED_PARAMETER_SHAPES[
            parameter_name
        ]
    )

    assert gradient.dtype == np.float64

    assert np.isfinite(gradient).all()


# ==========================================================
# 28. All backend values against the frozen notebook
# ==========================================================


@pytest.mark.parametrize(
    "backend_name",
    FROZEN_BACKEND_NAMES,
)
@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "component_name",
    FROZEN_OUTPUT_NAMES,
)
def test_frozen_backend_notebook_equivalence(
    frozen_all_backend_results,
    frozen_logp_table,
    backend_name,
    point_name,
    component_name,
):

    actual = frozen_all_backend_results[
        backend_name
    ][point_name]["values"][component_name]

    if component_name == "combined_likelihood":

        expected = frozen_reference_likelihood_total(
            frozen_logp_table,
            point_name,
        )

    else:

        expected = frozen_logp_table.loc[
            point_name,
            component_name,
        ]

    assert actual.shape == ()

    assert actual.dtype == np.float64

    assert np.isfinite(actual)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
    )


# ==========================================================
# 29. All backend values against independent references
# ==========================================================


@pytest.mark.parametrize(
    "backend_name",
    FROZEN_BACKEND_NAMES,
)
@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "component_name",
    FROZEN_OUTPUT_NAMES,
)
def test_frozen_backend_independent_equivalence(
    frozen_all_backend_results,
    frozen_independent_likelihood_results,
    backend_name,
    point_name,
    component_name,
):

    actual = frozen_all_backend_results[
        backend_name
    ][point_name]["values"][component_name]

    expected = frozen_independent_likelihood_results[
        point_name
    ][component_name]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
    )


# ==========================================================
# 30. Pairwise backend gradient equivalence
# ==========================================================


@pytest.mark.parametrize(
    "backend_a,backend_b",
    FROZEN_BACKEND_PAIRS,
)
@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "parameter_name",
    TRANSFORMED_PARAMETER_NAMES,
)
def test_frozen_backend_gradient_equivalence(
    frozen_all_backend_results,
    backend_a,
    backend_b,
    point_name,
    parameter_name,
):

    actual = frozen_all_backend_results[
        backend_a
    ][point_name]["gradients"][parameter_name]

    expected = frozen_all_backend_results[
        backend_b
    ][point_name]["gradients"][parameter_name]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=FROZEN_GRADIENT_ATOL,
        rtol=FROZEN_GRADIENT_RTOL,
        err_msg=(
            f"{backend_a} versus {backend_b}: "
            f"{point_name}, {parameter_name}"
        ),
    )


# ==========================================================
# 31. Pairwise backend likelihood value equivalence
# ==========================================================


@pytest.mark.parametrize(
    "backend_a,backend_b",
    FROZEN_BACKEND_PAIRS,
)
@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
@pytest.mark.parametrize(
    "component_name",
    FROZEN_OUTPUT_NAMES,
)
def test_frozen_backend_value_equivalence(
    frozen_all_backend_results,
    backend_a,
    backend_b,
    point_name,
    component_name,
):

    actual = frozen_all_backend_results[
        backend_a
    ][point_name]["values"][component_name]

    expected = frozen_all_backend_results[
        backend_b
    ][point_name]["values"][component_name]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=FROZEN_VALUE_ATOL,
        rtol=FROZEN_VALUE_RTOL,
    )


# ==========================================================
# 32. Backend repeatability and parameter immutability
# ==========================================================


@pytest.mark.parametrize(
    "backend_name",
    FROZEN_BACKEND_NAMES,
)
@pytest.mark.parametrize(
    "point_name",
    REFERENCE_POINTS,
)
def test_frozen_backend_repeatability(
    frozen_all_backend_evaluators,
    frozen_parameter_points,
    backend_name,
    point_name,
):

    evaluator = frozen_all_backend_evaluators[
        backend_name
    ]

    point = frozen_parameter_points[
        point_name
    ]

    before = {
        name: value.copy()
        for name, value in point.items()
    }

    baseline = evaluator(point)

    for _ in range(3):

        actual = evaluator(point)

        for group in (
            "values",
            "gradients",
        ):

            assert tuple(actual[group]) == (
                tuple(baseline[group])
            )

            for name in baseline[group]:

                np.testing.assert_array_equal(
                    actual[group][name],
                    baseline[group][name],
                )

    for name in point:

        np.testing.assert_array_equal(
            point[name],
            before[name],
        )


# ==========================================================
# 33. Aggregate numerical backend audit
# ==========================================================


def test_frozen_backend_aggregate_error(
    frozen_all_backend_results,
    frozen_independent_likelihood_results,
    frozen_logp_table,
):

    frozen_errors = {
        name: []
        for name in FROZEN_BACKEND_NAMES
    }

    independent_errors = {
        name: []
        for name in FROZEN_BACKEND_NAMES
    }

    gradient_errors = {
        pair: []
        for pair in FROZEN_BACKEND_PAIRS
    }

    gradient_counts = {
        pair: 0
        for pair in FROZEN_BACKEND_PAIRS
    }

    print("\nFrozen production likelihood backend audit")

    for point_name in REFERENCE_POINTS:

        print(f"\n  {point_name}")

        for backend_name in FROZEN_BACKEND_NAMES:

            values = frozen_all_backend_results[
                backend_name
            ][point_name]["values"]

            point_frozen_errors = []

            point_independent_errors = []

            for name in FROZEN_OUTPUT_NAMES:

                if name == "combined_likelihood":

                    expected = frozen_reference_likelihood_total(
                        frozen_logp_table,
                        point_name,
                    )

                else:

                    expected = frozen_logp_table.loc[
                        point_name,
                        name,
                    ]

                independent = (
                    frozen_independent_likelihood_results[
                        point_name
                    ][name]
                )

                frozen_error = float(
                    np.abs(values[name] - expected)
                )

                independent_error = float(
                    np.abs(values[name] - independent)
                )

                frozen_errors[backend_name].append(
                    frozen_error
                )

                independent_errors[backend_name].append(
                    independent_error
                )

                point_frozen_errors.append(
                    frozen_error
                )

                point_independent_errors.append(
                    independent_error
                )

            print(
                f"    {backend_name:16s} "
                f"frozen={max(point_frozen_errors):.16e} "
                f"independent={max(point_independent_errors):.16e}"
            )

        for pair in FROZEN_BACKEND_PAIRS:

            backend_a, backend_b = pair

            gradients_a = frozen_all_backend_results[
                backend_a
            ][point_name]["gradients"]

            gradients_b = frozen_all_backend_results[
                backend_b
            ][point_name]["gradients"]

            point_errors = []

            point_elements = 0

            for name in TRANSFORMED_PARAMETER_NAMES:

                actual = gradients_a[name]

                expected = gradients_b[name]

                assert actual.shape == expected.shape

                assert np.isfinite(actual).all()

                assert np.isfinite(expected).all()

                error = float(
                    np.max(
                        np.abs(actual - expected)
                    )
                )

                point_errors.append(error)

                point_elements += actual.size

            assert point_elements == 1809

            gradient_counts[pair] += point_elements

            gradient_errors[pair].extend(
                point_errors
            )

            print(
                f"    {backend_a} / {backend_b}: "
                f"n={point_elements:,}, "
                f"max_gradient_error={max(point_errors):.16e}"
            )

    print("\nAggregate likelihood value errors")

    for backend_name in FROZEN_BACKEND_NAMES:

        errors_frozen = frozen_errors[
            backend_name
        ]

        errors_independent = independent_errors[
            backend_name
        ]

        assert len(errors_frozen) == 35

        assert len(errors_independent) == 35

        assert np.isfinite(errors_frozen).all()

        assert np.isfinite(errors_independent).all()

        assert max(errors_frozen) <= (
            FROZEN_VALUE_ATOL
        )

        assert max(errors_independent) <= (
            FROZEN_VALUE_ATOL
        )

        print(
            f"  {backend_name:16s} "
            f"frozen={max(errors_frozen):.16e} "
            f"independent={max(errors_independent):.16e}"
        )

    print("\nAggregate transformed gradient errors")

    for pair in FROZEN_BACKEND_PAIRS:

        errors = gradient_errors[pair]

        assert len(errors) == 65

        assert gradient_counts[pair] == 9045

        assert np.isfinite(errors).all()

        assert max(errors) <= (
            FROZEN_GRADIENT_ATOL
        )

        print(
            f"  {pair[0]} / {pair[1]}: "
            f"n={gradient_counts[pair]:,}, "
            f"max_error={max(errors):.16e}"
        )

    total_gradient_comparisons = sum(
        gradient_counts.values()
    )

    assert total_gradient_comparisons == 27135

    print("\nNumerical acceptance summary")
    print("  Frozen parameter points: 5")
    print("  Transformed parameter families: 13")
    print("  Transformed dimensions per point: 1,809")
    print("  Unique gradient coordinates: 9,045")
    print("  Pairwise gradient comparisons: 27,135")
    print("  Backend/frozen value comparisons: 105")
    print("  Backend/independent value comparisons: 105")
    print("  Absolute value tolerance: 1e-8")
    print("  Absolute gradient tolerance: 1e-8")
    print("  Relative tolerance: 0")
    print("  Frozen notebook corrections: NONE")
    print("  Stored frozen notebook gradients: NONE")
    print("  Prior evaluations: NONE")
    print("  Joint model construction: NO")
    print("  Posterior sampling: NO")
    print("\nFROZEN BACKEND EQUIVALENCE: PASS")
