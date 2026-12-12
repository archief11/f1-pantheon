"""Unit tests for the joint Pantheon model builder.

These tests use synthetic statistical inputs and do not require
local production benchmarks, external data or posterior sampling.
"""

from copy import deepcopy
from dataclasses import dataclass, replace
import re

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import scipy.sparse as sp

from pantheon.config import Config
from pantheon.model.builder import (
    build_joint_model,
    validate_model_inputs,
)
from pantheon.model.indexing import (
    CenteringWeights,
    IndexedObservations,
    StateIndex,
)
from pantheon.model.operators import (
    ModelOperators,
    build_model_operators,
)
from pantheon.model.rankings import pack_rankings


POSITIVE_CONFIG_FIELDS = (
    "sigma_driver_base_prior",
    "sigma_driver_drift_prior",
    "sigma_car_prior",
    "gamma_tenure_sigma",
    "obs_sigma_prior",
    "student_t_nu",
    "hist_quali_tau_median",
    "hist_race_tau_median",
    "hist_tau_log_sigma",
)

OPERATOR_NAMES = (
    "L_driver",
    "P_driver",
    "P_car",
)

MODERN_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)

HISTORICAL_NAMES = (
    "hist_quali",
    "hist_race",
)


@dataclass(frozen=True, eq=False)
class BuilderInputs:
    """Complete synthetic inputs for the public builder interface."""

    observations: IndexedObservations
    index: StateIndex
    operators: ModelOperators
    hist_q_pack: dict
    hist_race_pack: dict
    cfg: Config

    def validate(self):
        return validate_model_inputs(
            self.observations,
            self.index,
            self.operators,
            self.hist_q_pack,
            self.hist_race_pack,
            cfg=self.cfg,
        )

    def build(self):
        return build_joint_model(
            self.observations,
            self.index,
            self.operators,
            self.hist_q_pack,
            self.hist_race_pack,
            cfg=self.cfg,
        )


def make_state_index():
    """Construct a small, explicitly ordered state population."""

    drivers = ["alpha", "bravo", "charlie"]

    driver_years = sorted(
        (driver, year)
        for driver in drivers
        for year in (1990, 1992, 2024, 2025)
    )

    constructor_years = sorted(
        (constructor, year)
        for constructor in (10, 20)
        for year in (1990, 1992, 2024, 2025)
    )

    d_map = {
        driver: position
        for position, driver in enumerate(drivers)
    }

    return StateIndex(
        active_driver_years=driver_years,
        dy_map={
            key: position
            for position, key in enumerate(driver_years)
        },
        unique_drivers=drivers,
        d_map=d_map,
        dy_to_driver=np.array(
            [d_map[driver] for driver, _ in driver_years],
            dtype=np.int64,
        ),
        active_constructor_years=constructor_years,
        csy_map={
            key: position
            for position, key in enumerate(constructor_years)
        },
    )


def make_modern_table(index, name):
    """Construct valid modern teammate observations."""

    rows = [
        (101, 2024, 10, "alpha", "bravo", 1, 2),
        (102, 2025, 20, "alpha", "charlie", 1, 3),
    ]

    table = pd.DataFrame(
        rows,
        columns=[
            "raceId",
            "year",
            "constructorId",
            "driver_a",
            "driver_b",
            "driverId_a",
            "driverId_b",
        ],
    )

    table["y"] = np.array(
        [0.25, -0.15],
        dtype=np.float64,
    )

    table["weight"] = np.array(
        [1.0, 0.5],
        dtype=np.float64,
    )

    tenure_column = (
        "tenure_diff"
        if name.endswith("contrast")
        else "tenure_mean"
    )

    table[tenure_column] = np.array(
        [0.2, 0.4],
        dtype=np.float64,
    )

    table["dy_a"] = np.array(
        [
            index.dy_map[(driver, year)]
            for driver, year in zip(
                table["driver_a"],
                table["year"],
            )
        ],
        dtype=np.int64,
    )

    table["dy_b"] = np.array(
        [
            index.dy_map[(driver, year)]
            for driver, year in zip(
                table["driver_b"],
                table["year"],
            )
        ],
        dtype=np.int64,
    )

    table["csy"] = np.array(
        [
            index.csy_map[(constructor, year)]
            for constructor, year in zip(
                table["constructorId"],
                table["year"],
            )
        ],
        dtype=np.int64,
    )

    if name == "q_contrast":
        table["session"] = ["q1", "q2"]

    elif name == "q1_level":
        table["session"] = ["q1", "q1"]

    return table


def make_historical_table(index):
    """Construct two historical rankings with unequal field sizes."""

    table = pd.DataFrame(
        [
            (11, 1990, 10, "alpha", 1, 1.0, 0.1),
            (11, 1990, 10, "bravo", 2, 2.0, 0.2),
            (11, 1990, 20, "charlie", 3, 3.0, 0.3),
            (12, 1992, 20, "bravo", 2, 1.0, 0.4),
            (12, 1992, 10, "alpha", 1, 2.0, 0.5),
        ],
        columns=[
            "raceId",
            "year",
            "constructorId",
            "driver",
            "driverId",
            "rank_value",
            "tenure_c",
        ],
    )

    table["dy"] = np.array(
        [
            index.dy_map[(driver, year)]
            for driver, year in zip(
                table["driver"],
                table["year"],
            )
        ],
        dtype=np.int64,
    )

    table["csy"] = np.array(
        [
            index.csy_map[(constructor, year)]
            for constructor, year in zip(
                table["constructorId"],
                table["year"],
            )
        ],
        dtype=np.int64,
    )

    return table


@pytest.fixture
def inputs(tmp_path):
    """Provide fresh, benchmark-independent builder inputs."""

    cfg = Config(
        data_dir=str(tmp_path / "data"),
        output_dir=str(tmp_path / "output"),
        ceiling_year=2025,
    )

    index = make_state_index()

    weights = CenteringWeights(
        dy_weight=np.ones(
            index.n_driver_years,
            dtype=np.float64,
        ),
        csy_weight=np.ones(
            index.n_constructor_years,
            dtype=np.float64,
        ),
    )

    operators = build_model_operators(
        index,
        weights,
        rho=cfg.rho_driver,
    )

    tables = {
        name: make_modern_table(index, name)
        for name in MODERN_NAMES
    }

    tables.update(
        {
            name: make_historical_table(index)
            for name in HISTORICAL_NAMES
        }
    )

    observations = IndexedObservations(**tables)

    return BuilderInputs(
        observations=observations,
        index=index,
        operators=operators,
        hist_q_pack=pack_rankings(observations.hist_quali),
        hist_race_pack=pack_rankings(observations.hist_race),
        cfg=cfg,
    )


def assert_rejected(inputs, exception_type, message):
    """Require the expected exception and diagnostic message."""

    with pytest.raises(
        exception_type,
        match=re.escape(message),
    ):
        inputs.validate()


def assert_inputs_unchanged(actual, expected):
    """Compare all caller-owned statistical inputs."""

    assert actual.cfg == expected.cfg

    for name in (
        "active_driver_years",
        "dy_map",
        "unique_drivers",
        "d_map",
        "active_constructor_years",
        "csy_map",
    ):
        assert (
            getattr(actual.index, name)
            == getattr(expected.index, name)
        )

    np.testing.assert_array_equal(
        actual.index.dy_to_driver,
        expected.index.dy_to_driver,
        strict=True,
    )

    for name in MODERN_NAMES + HISTORICAL_NAMES:

        pd.testing.assert_frame_equal(
            getattr(actual.observations, name),
            getattr(expected.observations, name),
            check_exact=True,
        )

    for name in OPERATOR_NAMES:

        left = getattr(actual.operators, name)
        right = getattr(expected.operators, name)

        assert left.shape == right.shape
        assert left.dtype == right.dtype
        assert left.format == right.format

        for attribute in ("data", "indices", "indptr"):

            np.testing.assert_array_equal(
                getattr(left, attribute),
                getattr(right, attribute),
                strict=True,
            )

    for name in ("hist_q_pack", "hist_race_pack"):

        left = getattr(actual, name)
        right = getattr(expected, name)

        assert left.keys() == right.keys()

        for key in left:

            if isinstance(left[key], np.ndarray):

                np.testing.assert_array_equal(
                    left[key],
                    right[key],
                    strict=True,
                )

            else:
                assert type(left[key]) is type(right[key])
                assert left[key] == right[key]


# ---------------------------------------------------------------------
# Valid synthetic inputs
# ---------------------------------------------------------------------


def test_synthetic_state_dimensions(inputs):

    assert inputs.index.n_drivers == 3
    assert inputs.index.n_driver_years == 12
    assert inputs.index.n_driver_transitions == 9
    assert inputs.index.n_constructor_years == 8


def test_synthetic_operator_dimensions(inputs):

    assert inputs.operators.L_driver.shape == (12, 9)
    assert inputs.operators.P_driver.shape == (12, 12)
    assert inputs.operators.P_car.shape == (8, 8)

    for name in OPERATOR_NAMES:

        matrix = getattr(inputs.operators, name)

        assert sp.isspmatrix_csr(matrix)
        assert matrix.dtype == np.dtype(np.float64)


def test_synthetic_observation_dimensions(inputs):

    assert inputs.observations.n_modern_observations == 8
    assert inputs.observations.n_historical_rankings == 10
    assert inputs.observations.n_likelihood_input_rows == 18


@pytest.mark.parametrize(
    "name",
    ["hist_q_pack", "hist_race_pack"],
)
def test_synthetic_ranking_dimensions(inputs, name):

    packed = getattr(inputs, name)

    assert packed["n_races"] == 2
    assert packed["max_field"] == 3

    np.testing.assert_array_equal(
        packed["valid"].sum(axis=1),
        [3, 2],
    )

    np.testing.assert_array_equal(
        packed["choice"].sum(axis=1),
        [2, 1],
    )

    assert np.count_nonzero(~packed["valid"]) == 1


def test_valid_inputs_return_none(inputs):

    assert inputs.validate() is None


def test_validation_does_not_construct_model(
    inputs,
    monkeypatch,
):

    def forbidden_model(*args, **kwargs):
        pytest.fail("Validation attempted model construction")

    monkeypatch.setattr(pm, "Model", forbidden_model)

    assert inputs.validate() is None


def test_validation_preserves_inputs(inputs):

    expected = deepcopy(inputs)

    assert inputs.validate() is None

    assert_inputs_unchanged(inputs, expected)


def test_validation_repeatability(inputs):

    expected = deepcopy(inputs)

    for _ in range(3):
        assert inputs.validate() is None

    assert_inputs_unchanged(inputs, expected)


# ---------------------------------------------------------------------
# Public input type contracts
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, message",
    [
        ("cfg", "cfg must be a Config instance."),
        ("index", "index must be a StateIndex instance."),
        (
            "operators",
            "operators must be a ModelOperators instance.",
        ),
        (
            "observations",
            "observations must be an IndexedObservations instance.",
        ),
    ],
)
def test_invalid_public_input_type(inputs, name, message):

    invalid = replace(inputs, **{name: None})

    assert_rejected(invalid, TypeError, message)


# ---------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------


@pytest.mark.parametrize("field", POSITIVE_CONFIG_FIELDS)
@pytest.mark.parametrize(
    "value",
    [True, np.bool_(False), "0.5", None, 1.0 + 0.0j],
)
def test_config_requires_numeric_scalar(inputs, field, value):

    cfg = replace(inputs.cfg, **{field: value})

    assert_rejected(
        replace(inputs, cfg=cfg),
        ValueError,
        f"Config.{field} must be a numeric scalar.",
    )


@pytest.mark.parametrize("field", POSITIVE_CONFIG_FIELDS)
@pytest.mark.parametrize(
    "value",
    [0, -1.0, np.nan, np.inf, -np.inf],
)
def test_config_requires_positive_finite_value(
    inputs,
    field,
    value,
):

    cfg = replace(inputs.cfg, **{field: value})

    assert_rejected(
        replace(inputs, cfg=cfg),
        ValueError,
        f"Config.{field} must be finite and strictly positive.",
    )


@pytest.mark.parametrize("field", POSITIVE_CONFIG_FIELDS)
@pytest.mark.parametrize(
    "value",
    [1, 0.5, np.int64(2), np.float64(0.75)],
)
def test_config_accepts_positive_numeric_scalars(
    inputs,
    field,
    value,
):

    cfg = replace(inputs.cfg, **{field: value})

    assert replace(inputs, cfg=cfg).validate() is None


# ---------------------------------------------------------------------
# State index validation
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "field, message",
    [
        (
            "unique_drivers",
            "StateIndex contains no drivers.",
        ),
        (
            "active_driver_years",
            "StateIndex contains no driver-season states.",
        ),
        (
            "active_constructor_years",
            "StateIndex contains no constructor-season states.",
        ),
    ],
)
def test_empty_state_population(inputs, field, message):

    index = replace(inputs.index, **{field: []})

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        message,
    )


def test_driver_season_count_smaller_than_driver_count(inputs):

    index = replace(
        inputs.index,
        active_driver_years=inputs.index.active_driver_years[:1],
    )

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        "Driver-season count is smaller than driver count.",
    )


@pytest.mark.parametrize(
    "field",
    [
        "unique_drivers",
        "active_driver_years",
        "active_constructor_years",
    ],
)
def test_duplicate_state_keys(inputs, field):

    keys = list(getattr(inputs.index, field))
    keys[-1] = keys[0]

    index = replace(inputs.index, **{field: keys})

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        "contains duplicate state keys.",
    )


@pytest.mark.parametrize(
    "field",
    ["dy_map", "d_map", "csy_map"],
)
def test_state_mapping_order_mismatch(inputs, field):

    mapping = dict(getattr(inputs.index, field))
    key = next(iter(mapping))
    mapping[key] = 999

    index = replace(inputs.index, **{field: mapping})

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        f"StateIndex.{field} disagrees with its state ordering.",
    )


@pytest.mark.parametrize(
    "field",
    ["dy_map", "d_map", "csy_map"],
)
@pytest.mark.parametrize("value", [False, 0.0])
def test_state_mapping_requires_integer_storage(
    inputs,
    field,
    value,
):

    mapping = dict(getattr(inputs.index, field))

    key = next(
        key
        for key, position in mapping.items()
        if position == 0
    )

    mapping[key] = value

    index = replace(inputs.index, **{field: mapping})

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        f"StateIndex.{field} must contain integer indices.",
    )


def test_driver_mapping_requires_numpy_array(inputs):

    index = replace(
        inputs.index,
        dy_to_driver=inputs.index.dy_to_driver.tolist(),
    )

    assert_rejected(
        replace(inputs, index=index),
        TypeError,
        "StateIndex.dy_to_driver must be a NumPy array.",
    )


@pytest.mark.parametrize(
    "dtype",
    [np.int32, np.float64, np.uint64, np.bool_],
)
def test_driver_mapping_requires_int64(inputs, dtype):

    index = replace(
        inputs.index,
        dy_to_driver=inputs.index.dy_to_driver.astype(dtype),
    )

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        "StateIndex.dy_to_driver must use int64 indices.",
    )


@pytest.mark.parametrize(
    "shape",
    [(12, 1), (1, 12), (3, 4)],
)
def test_driver_mapping_rejects_invalid_shape(inputs, shape):

    index = replace(
        inputs.index,
        dy_to_driver=inputs.index.dy_to_driver.reshape(shape),
    )

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        "StateIndex.dy_to_driver has an inconsistent shape.",
    )


@pytest.mark.parametrize("value", [-1, 3, 999])
def test_driver_mapping_rejects_out_of_range_indices(
    inputs,
    value,
):

    mapping = inputs.index.dy_to_driver.copy()
    mapping[0] = value

    index = replace(
        inputs.index,
        dy_to_driver=mapping,
    )

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        "StateIndex.dy_to_driver contains out-of-range indices.",
    )


def test_driver_mapping_rejects_inconsistent_identity(inputs):

    mapping = inputs.index.dy_to_driver.copy()
    mapping[0] = (mapping[0] + 1) % inputs.index.n_drivers

    index = replace(
        inputs.index,
        dy_to_driver=mapping,
    )

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        "StateIndex.dy_to_driver disagrees with driver-season keys.",
    )


def test_unknown_driver_in_driver_season_population(inputs):

    keys = list(inputs.index.active_driver_years)

    _, year = keys[0]
    keys[0] = ("unknown", year)

    index = replace(
        inputs.index,
        active_driver_years=keys,
        dy_map={
            key: position
            for position, key in enumerate(keys)
        },
    )

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        "Unknown driver in driver-season states:",
    )


def test_driver_without_active_season_states(inputs):

    drivers = list(inputs.index.unique_drivers)
    drivers.append("unused")

    index = replace(
        inputs.index,
        unique_drivers=drivers,
        d_map={
            driver: position
            for position, driver in enumerate(drivers)
        },
    )

    assert_rejected(
        replace(inputs, index=index),
        ValueError,
        "StateIndex contains drivers without active season states.",
    )


# ---------------------------------------------------------------------
# Sparse operator validation
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", OPERATOR_NAMES)
@pytest.mark.parametrize(
    "storage",
    ["dense", "csc", "coo"],
)
def test_operator_requires_csr_matrix(inputs, name, storage):

    matrix = getattr(inputs.operators, name)

    if storage == "dense":
        invalid = matrix.toarray()

    elif storage == "csc":
        invalid = matrix.tocsc()

    else:
        invalid = matrix.tocoo()

    operators = replace(
        inputs.operators,
        **{name: invalid},
    )

    assert_rejected(
        replace(inputs, operators=operators),
        TypeError,
        f"ModelOperators.{name} must be a CSR matrix.",
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_operator_requires_float64(inputs, name, dtype):

    matrix = getattr(inputs.operators, name).astype(dtype)

    operators = replace(
        inputs.operators,
        **{name: matrix},
    )

    assert_rejected(
        replace(inputs, operators=operators),
        ValueError,
        f"ModelOperators.{name} must use float64 storage.",
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_operator_rejects_invalid_shape(inputs, name):

    matrix = getattr(inputs.operators, name)

    invalid = sp.csr_matrix(
        (matrix.shape[0] + 1, matrix.shape[1]),
        dtype=np.float64,
    )

    operators = replace(
        inputs.operators,
        **{name: invalid},
    )

    assert_rejected(
        replace(inputs, operators=operators),
        ValueError,
        f"ModelOperators.{name} has shape",
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_operator_rejects_nonfinite_coefficients(
    inputs,
    name,
    value,
):

    matrix = getattr(inputs.operators, name).copy()

    assert matrix.nnz > 0

    matrix.data[0] = value

    operators = replace(
        inputs.operators,
        **{name: matrix},
    )

    assert_rejected(
        replace(inputs, operators=operators),
        ValueError,
        f"ModelOperators.{name} contains non-finite coefficients.",
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_operator_rejects_invalid_csr_storage(inputs, name):

    matrix = getattr(inputs.operators, name).copy()

    assert matrix.nnz > 0

    matrix.indices[0] = matrix.shape[1]

    operators = replace(
        inputs.operators,
        **{name: matrix},
    )

    assert_rejected(
        replace(inputs, operators=operators),
        ValueError,
        f"ModelOperators.{name} has invalid CSR storage.",
    )



# ---------------------------------------------------------------------
# Observation table validation helpers
# ---------------------------------------------------------------------


def replace_observation_table(inputs, name, table):
    """Replace one observation table without rebuilding other inputs."""

    observations = replace(
        inputs.observations,
        **{name: table},
    )

    return replace(inputs, observations=observations)


def copy_observation_table(inputs, name):
    """Return an independent copy of one observation table."""

    return getattr(inputs.observations, name).copy(deep=True)


def reject_observation_table(
    inputs,
    name,
    table,
    message,
    exception_type=ValueError,
):

    invalid = replace_observation_table(
        inputs,
        name,
        table,
    )

    assert_rejected(
        invalid,
        exception_type,
        f"{name}{message}",
    )


def tenure_column(name):

    if name in HISTORICAL_NAMES:
        return "tenure_c"

    if name.endswith("contrast"):
        return "tenure_diff"

    return "tenure_mean"


# ---------------------------------------------------------------------
# Common observation table structure
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
def test_observation_table_requires_dataframe(inputs, name):

    reject_observation_table(
        inputs,
        name,
        None,
        " must be a pandas DataFrame.",
        TypeError,
    )


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
def test_observation_table_rejects_empty_dataframe(inputs, name):

    table = copy_observation_table(inputs, name).iloc[:0]

    message = (
        " contains no ranking observations."
        if name in HISTORICAL_NAMES
        else " contains no observations."
    )

    reject_observation_table(
        inputs,
        name,
        table,
        message,
    )


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
def test_observation_table_rejects_duplicate_columns(inputs, name):

    table = copy_observation_table(inputs, name)

    table = pd.concat(
        [table, table[["year"]]],
        axis=1,
    )

    reject_observation_table(
        inputs,
        name,
        table,
        " contains duplicate column names.",
    )


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
@pytest.mark.parametrize(
    "column",
    ["raceId", "year", "constructorId", "csy"],
)
def test_observation_table_requires_common_columns(
    inputs,
    name,
    column,
):

    table = copy_observation_table(inputs, name)
    table = table.drop(columns=column)

    reject_observation_table(
        inputs,
        name,
        table,
        f" is missing required columns: ['{column}'].",
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
@pytest.mark.parametrize(
    "column",
    [
        "driver_a",
        "driver_b",
        "driverId_a",
        "driverId_b",
        "dy_a",
        "dy_b",
        "y",
        "weight",
        "tenure",
    ],
)
def test_modern_table_requires_channel_columns(
    inputs,
    name,
    column,
):

    if column == "tenure":
        column = tenure_column(name)

    table = copy_observation_table(inputs, name)
    table = table.drop(columns=column)

    reject_observation_table(
        inputs,
        name,
        table,
        f" is missing required columns: ['{column}'].",
    )


@pytest.mark.parametrize(
    "name",
    ["q_contrast", "q1_level"],
)
def test_qualifying_table_requires_session_column(inputs, name):

    table = copy_observation_table(inputs, name)
    table = table.drop(columns="session")

    reject_observation_table(
        inputs,
        name,
        table,
        " is missing required columns: ['session'].",
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
@pytest.mark.parametrize(
    "column",
    ["driver", "driverId", "dy", "rank_value", "tenure_c"],
)
def test_historical_table_requires_ranking_columns(
    inputs,
    name,
    column,
):

    table = copy_observation_table(inputs, name)
    table = table.drop(columns=column)

    reject_observation_table(
        inputs,
        name,
        table,
        f" is missing required columns: ['{column}'].",
    )


# ---------------------------------------------------------------------
# Numeric observation columns
# ---------------------------------------------------------------------


NUMERIC_OBSERVATION_COLUMNS = [
    (name, column)
    for name in MODERN_NAMES
    for column in ("y", "weight", tenure_column(name))
] + [
    (name, column)
    for name in HISTORICAL_NAMES
    for column in ("rank_value", "tenure_c")
]


@pytest.mark.parametrize(
    "name, column",
    NUMERIC_OBSERVATION_COLUMNS,
)
def test_observation_numeric_column_rejects_missing_values(
    inputs,
    name,
    column,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], column] = np.nan

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} contains missing values.",
    )


@pytest.mark.parametrize(
    "name, column",
    NUMERIC_OBSERVATION_COLUMNS,
)
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_observation_numeric_column_rejects_infinity(
    inputs,
    name,
    column,
    value,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], column] = value

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} contains non-finite values.",
    )


@pytest.mark.parametrize(
    "name, column",
    NUMERIC_OBSERVATION_COLUMNS,
)
@pytest.mark.parametrize(
    "storage",
    ["string", "bool", "complex"],
)
def test_observation_numeric_column_requires_real_storage(
    inputs,
    name,
    column,
    storage,
):

    table = copy_observation_table(inputs, name)

    if storage == "string":
        table[column] = table[column].astype(str)

    elif storage == "bool":
        table[column] = table[column].astype(bool)

    else:
        table[column] = table[column].astype(np.complex128)

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} must contain real numeric values.",
    )


# ---------------------------------------------------------------------
# Integer observation columns
# ---------------------------------------------------------------------


INTEGER_OBSERVATION_COLUMNS = [
    (name, column)
    for name in MODERN_NAMES
    for column in (
        "raceId",
        "year",
        "constructorId",
        "driverId_a",
        "driverId_b",
        "dy_a",
        "dy_b",
        "csy",
    )
] + [
    (name, column)
    for name in HISTORICAL_NAMES
    for column in (
        "raceId",
        "year",
        "constructorId",
        "driverId",
        "dy",
        "csy",
    )
]


@pytest.mark.parametrize(
    "name, column",
    INTEGER_OBSERVATION_COLUMNS,
)
def test_observation_integer_column_rejects_missing_values(
    inputs,
    name,
    column,
):

    table = copy_observation_table(inputs, name)

    table[column] = table[column].astype("Int64")
    table.loc[table.index[0], column] = pd.NA

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} contains missing values.",
    )


@pytest.mark.parametrize(
    "name, column",
    INTEGER_OBSERVATION_COLUMNS,
)
@pytest.mark.parametrize(
    "storage",
    ["float64", "bool", "str"],
)
def test_observation_integer_column_requires_integer_storage(
    inputs,
    name,
    column,
    storage,
):

    table = copy_observation_table(inputs, name)
    table[column] = table[column].astype(storage)

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} must use integer storage.",
    )


IDENTIFIER_COLUMNS = [
    (name, column)
    for name in MODERN_NAMES
    for column in (
        "raceId",
        "constructorId",
        "driverId_a",
        "driverId_b",
    )
] + [
    (name, column)
    for name in HISTORICAL_NAMES
    for column in (
        "raceId",
        "constructorId",
        "driverId",
    )
]


@pytest.mark.parametrize(
    "name, column",
    IDENTIFIER_COLUMNS,
)
@pytest.mark.parametrize("value", [0, -1])
def test_observation_identifiers_must_be_positive(
    inputs,
    name,
    column,
    value,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], column] = value

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} must contain positive identifiers.",
    )


# ---------------------------------------------------------------------
# Coverage and state-index bounds
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", MODERN_NAMES)
@pytest.mark.parametrize("year", [1995, 2026])
def test_modern_observation_rejects_outside_coverage(
    inputs,
    name,
    year,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], "year"] = year

    reject_observation_table(
        inputs,
        name,
        table,
        ".year is outside configured modern coverage.",
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
@pytest.mark.parametrize("year", [1981, 1996])
def test_historical_observation_rejects_outside_coverage(
    inputs,
    name,
    year,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], "year"] = year

    reject_observation_table(
        inputs,
        name,
        table,
        ".year is outside configured historical coverage.",
    )


STATE_INDEX_COLUMNS = [
    (name, column)
    for name in MODERN_NAMES
    for column in ("dy_a", "dy_b", "csy")
] + [
    (name, column)
    for name in HISTORICAL_NAMES
    for column in ("dy", "csy")
]


@pytest.mark.parametrize(
    "name, column",
    STATE_INDEX_COLUMNS,
)
@pytest.mark.parametrize("boundary", ["negative", "upper"])
def test_observation_rejects_out_of_range_state_indices(
    inputs,
    name,
    column,
    boundary,
):

    table = copy_observation_table(inputs, name)

    upper_bound = (
        inputs.index.n_constructor_years
        if column == "csy"
        else inputs.index.n_driver_years
    )

    value = -1 if boundary == "negative" else upper_bound

    table.loc[table.index[0], column] = value

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} contains out-of-range state indices.",
    )


# ---------------------------------------------------------------------
# Driver identities and state correspondence
# ---------------------------------------------------------------------


DRIVER_IDENTITY_COLUMNS = [
    (name, column)
    for name in MODERN_NAMES
    for column in ("driver_a", "driver_b")
] + [
    (name, "driver")
    for name in HISTORICAL_NAMES
]


@pytest.mark.parametrize(
    "name, column",
    DRIVER_IDENTITY_COLUMNS,
)
def test_observation_driver_identity_rejects_missing_values(
    inputs,
    name,
    column,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], column] = None

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} contains missing identities.",
    )


@pytest.mark.parametrize(
    "name, column",
    DRIVER_IDENTITY_COLUMNS,
)
@pytest.mark.parametrize("value", ["", "   ", 123])
def test_observation_driver_identity_rejects_invalid_values(
    inputs,
    name,
    column,
    value,
):

    table = copy_observation_table(inputs, name)

    table[column] = table[column].astype(object)
    table.loc[table.index[0], column] = value

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} contains invalid driver identities.",
    )


@pytest.mark.parametrize(
    "name, column",
    DRIVER_IDENTITY_COLUMNS,
)
def test_observation_driver_identity_must_match_state(
    inputs,
    name,
    column,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], column] = "unknown"

    reject_observation_table(
        inputs,
        name,
        table,
        f".{column} disagrees with indexed driver states.",
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
@pytest.mark.parametrize("suffix", ["a", "b"])
def test_modern_driver_state_must_match_season(
    inputs,
    name,
    suffix,
):

    table = copy_observation_table(inputs, name)

    row = table.index[0]
    driver = table.loc[row, f"driver_{suffix}"]

    table.loc[row, f"dy_{suffix}"] = (
        inputs.index.dy_map[(driver, 2025)]
    )

    reject_observation_table(
        inputs,
        name,
        table,
        f".driver_{suffix} disagrees with indexed driver seasons.",
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_historical_driver_state_must_match_season(inputs, name):

    table = copy_observation_table(inputs, name)

    row = table.index[0]
    driver = table.loc[row, "driver"]

    table.loc[row, "dy"] = (
        inputs.index.dy_map[(driver, 1992)]
    )

    reject_observation_table(
        inputs,
        name,
        table,
        ".year disagrees with indexed driver seasons.",
    )


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
def test_observation_constructor_must_match_state(inputs, name):

    table = copy_observation_table(inputs, name)

    row = table.index[0]
    year = table.loc[row, "year"]

    assert table.loc[row, "constructorId"] == 10

    table.loc[row, "csy"] = (
        inputs.index.csy_map[(20, year)]
    )

    reject_observation_table(
        inputs,
        name,
        table,
        ".constructorId disagrees with indexed constructors.",
    )


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
def test_observation_constructor_state_must_match_season(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)

    row = table.index[0]
    constructor = table.loc[row, "constructorId"]

    wrong_year = (
        1992
        if name in HISTORICAL_NAMES
        else 2025
    )

    table.loc[row, "csy"] = (
        inputs.index.csy_map[(constructor, wrong_year)]
    )

    reject_observation_table(
        inputs,
        name,
        table,
        ".year disagrees with indexed constructor seasons.",
    )


# ---------------------------------------------------------------------
# Modern observation semantics
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", MODERN_NAMES)
@pytest.mark.parametrize("weight", [0.0, -0.5])
def test_modern_observation_requires_positive_weight(
    inputs,
    name,
    weight,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], "weight"] = weight

    reject_observation_table(
        inputs,
        name,
        table,
        ".weight must be strictly positive.",
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_observation_rejects_identical_teammate_states(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)

    row = table.index[0]
    table.loc[row, "dy_b"] = table.loc[row, "dy_a"]

    reject_observation_table(
        inputs,
        name,
        table,
        " contains identical teammate state indices.",
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_observation_rejects_identical_teammate_ids(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)

    row = table.index[0]
    table.loc[row, "driverId_b"] = table.loc[row, "driverId_a"]

    reject_observation_table(
        inputs,
        name,
        table,
        " contains identical teammate driver identifiers.",
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_observation_rejects_repeated_teammate_identity(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)

    row = table.index[0]
    driver = table.loc[row, "driver_a"]

    table.loc[row, "dy_b"] = (
        inputs.index.dy_map[(driver, 2025)]
    )

    reject_observation_table(
        inputs,
        name,
        table,
        " contains repeated teammate identities.",
    )


@pytest.mark.parametrize(
    "name, session",
    [
        ("q_contrast", "q4"),
        ("q_contrast", "race"),
        ("q_contrast", "Q1"),
        ("q_contrast", None),
        ("q1_level", "q2"),
        ("q1_level", "q3"),
        ("q1_level", None),
    ],
)
def test_qualifying_observation_rejects_invalid_session(
    inputs,
    name,
    session,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], "session"] = session

    reject_observation_table(
        inputs,
        name,
        table,
        ".session contains invalid session labels;",
    )


@pytest.mark.parametrize("session", ["q1", "q2", "q3"])
def test_qualifying_contrast_accepts_valid_sessions(
    inputs,
    session,
):

    table = copy_observation_table(inputs, "q_contrast")
    table.loc[table.index[0], "session"] = session

    valid = replace_observation_table(
        inputs,
        "q_contrast",
        table,
    )

    assert valid.validate() is None


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_observation_rejects_duplicate_pair_keys(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)

    table = pd.concat(
        [table, table.iloc[[0]]],
        ignore_index=True,
    )

    reject_observation_table(
        inputs,
        name,
        table,
        " contains duplicate observation pair keys.",
    )


@pytest.mark.parametrize("name", MODERN_NAMES)
def test_modern_observation_accepts_nonunique_dataframe_index(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)
    table.index = [7] * len(table)

    valid = replace_observation_table(
        inputs,
        name,
        table,
    )

    assert valid.validate() is None


# ---------------------------------------------------------------------
# Historical observation semantics
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
@pytest.mark.parametrize("rank", [0.0, -1.0])
def test_historical_observation_requires_positive_rank(
    inputs,
    name,
    rank,
):

    table = copy_observation_table(inputs, name)
    table.loc[table.index[0], "rank_value"] = rank

    reject_observation_table(
        inputs,
        name,
        table,
        ".rank_value must be strictly positive.",
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_historical_race_cannot_span_multiple_seasons(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)

    # Both rows remain individually consistent with their
    # indexed states, but now belong to the same raceId.
    table.loc[table["raceId"] == 12, "raceId"] = 11

    reject_observation_table(
        inputs,
        name,
        table,
        " contains races spanning multiple seasons.",
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_historical_ranking_requires_two_drivers(inputs, name):

    table = copy_observation_table(inputs, name)

    last_race = table.index[table["raceId"] == 12]
    table = table.drop(index=last_race[-1])

    reject_observation_table(
        inputs,
        name,
        table,
        " contains rankings with fewer than two drivers.",
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_historical_race_rejects_duplicate_driver_identifiers(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)

    first = table.index[0]
    second = table.index[1]

    table.loc[second, "driverId"] = (
        table.loc[first, "driverId"]
    )

    reject_observation_table(
        inputs,
        name,
        table,
        " contains duplicate race-driver identifiers.",
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_historical_race_rejects_duplicate_driver_states(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)

    first = table.index[0]
    second = table.index[1]

    table.loc[second, "driver"] = table.loc[first, "driver"]
    table.loc[second, "dy"] = table.loc[first, "dy"]

    reject_observation_table(
        inputs,
        name,
        table,
        " contains duplicate race-driver states.",
    )


@pytest.mark.parametrize("name", HISTORICAL_NAMES)
def test_historical_observation_accepts_nonunique_dataframe_index(
    inputs,
    name,
):

    table = copy_observation_table(inputs, name)
    table.index = [7] * len(table)

    valid = replace_observation_table(
        inputs,
        name,
        table,
    )

    assert valid.validate() is None


# ---------------------------------------------------------------------
# Validation failure and caller-input preservation
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    MODERN_NAMES + HISTORICAL_NAMES,
)
def test_invalid_observation_does_not_modify_valid_inputs(
    inputs,
    name,
):

    expected = deepcopy(inputs)

    table = copy_observation_table(inputs, name)
    table = table.drop(columns="year")

    invalid = replace_observation_table(
        inputs,
        name,
        table,
    )

    invalid_expected = deepcopy(invalid)

    assert_rejected(
        invalid,
        ValueError,
        f"{name} is missing required columns: ['year'].",
    )

    assert_inputs_unchanged(inputs, expected)
    assert_inputs_unchanged(invalid, invalid_expected)

    assert inputs.validate() is None



# ---------------------------------------------------------------------
# Historical ranking pack validation helpers
# ---------------------------------------------------------------------


PACK_NAMES = (
    "hist_q_pack",
    "hist_race_pack",
)

PACK_ARRAY_KEYS = (
    "dy",
    "csy",
    "tenure",
    "valid",
    "choice",
    "candidate_mask",
    "raceId",
    "year",
)

PACK_SCALAR_KEYS = (
    "n_races",
    "max_field",
)

PACK_KEYS = PACK_ARRAY_KEYS + PACK_SCALAR_KEYS

PACK_SOURCE_TABLES = {
    "hist_q_pack": "hist_quali",
    "hist_race_pack": "hist_race",
}

PACK_DTYPES = {
    "dy": np.int64,
    "csy": np.int64,
    "tenure": np.float64,
    "valid": np.bool_,
    "choice": np.bool_,
    "candidate_mask": np.bool_,
    "raceId": np.int64,
    "year": np.int64,
}


def copy_ranking_pack(inputs, name):

    return deepcopy(getattr(inputs, name))


def reject_ranking_pack(
    inputs,
    name,
    packed,
    message,
    exception_type=ValueError,
):

    invalid = replace(inputs, **{name: packed})

    assert_rejected(
        invalid,
        exception_type,
        f"{name}{message}",
    )


# ---------------------------------------------------------------------
# Pack inventory and scalar contracts
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_requires_dictionary(inputs, name):

    reject_ranking_pack(
        inputs,
        name,
        None,
        " must be a ranking pack dictionary.",
        TypeError,
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("key", PACK_KEYS)
def test_ranking_pack_requires_all_keys(inputs, name, key):

    packed = copy_ranking_pack(inputs, name)
    del packed[key]

    reject_ranking_pack(
        inputs,
        name,
        packed,
        f" has an invalid key inventory; missing=['{key}']",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_rejects_unexpected_keys(inputs, name):

    packed = copy_ranking_pack(inputs, name)
    packed["unexpected"] = 1

    reject_ranking_pack(
        inputs,
        name,
        packed,
        " has an invalid key inventory; missing=[], unexpected=['unexpected']",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("key", PACK_SCALAR_KEYS)
@pytest.mark.parametrize(
    "value",
    [True, np.bool_(False), 2.0, "2", None, np.array(2)],
)
def test_ranking_pack_requires_integer_scalars(
    inputs,
    name,
    key,
    value,
):

    packed = copy_ranking_pack(inputs, name)
    packed[key] = value

    reject_ranking_pack(
        inputs,
        name,
        packed,
        f".{key} must be an integer scalar.",
        TypeError,
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("key", PACK_SCALAR_KEYS)
@pytest.mark.parametrize("dtype", [int, np.int32, np.int64])
def test_ranking_pack_accepts_integer_scalar_types(
    inputs,
    name,
    key,
    dtype,
):

    packed = copy_ranking_pack(inputs, name)
    packed[key] = dtype(packed[key])

    valid = replace(inputs, **{name: packed})

    assert valid.validate() is None


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("value", [0, -1])
def test_ranking_pack_requires_positive_race_count(
    inputs,
    name,
    value,
):

    packed = copy_ranking_pack(inputs, name)
    packed["n_races"] = value

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".n_races must be strictly positive.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("value", [-1, 0, 1])
def test_ranking_pack_requires_minimum_field_size(
    inputs,
    name,
    value,
):

    packed = copy_ranking_pack(inputs, name)
    packed["max_field"] = value

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".max_field must be at least two.",
    )


# ---------------------------------------------------------------------
# Pack array storage and dimensions
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("key", PACK_ARRAY_KEYS)
def test_ranking_pack_requires_numpy_arrays(inputs, name, key):

    packed = copy_ranking_pack(inputs, name)
    packed[key] = packed[key].tolist()

    reject_ranking_pack(
        inputs,
        name,
        packed,
        f".{key} must be a NumPy array.",
        TypeError,
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("key", PACK_ARRAY_KEYS)
def test_ranking_pack_rejects_incorrect_array_shape(
    inputs,
    name,
    key,
):

    packed = copy_ranking_pack(inputs, name)

    values = packed[key]

    packed[key] = np.expand_dims(values, axis=0)

    reject_ranking_pack(
        inputs,
        name,
        packed,
        f".{key} has shape",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("key", PACK_ARRAY_KEYS)
def test_ranking_pack_requires_exact_array_dtype(
    inputs,
    name,
    key,
):

    packed = copy_ranking_pack(inputs, name)

    expected = np.dtype(PACK_DTYPES[key])

    if expected == np.dtype(np.bool_):
        wrong_dtype = np.int64

    elif expected == np.dtype(np.float64):
        wrong_dtype = np.float32

    else:
        wrong_dtype = np.int32

    packed[key] = packed[key].astype(wrong_dtype)

    reject_ranking_pack(
        inputs,
        name,
        packed,
        f".{key} must use {expected} storage.",
    )


# ---------------------------------------------------------------------
# Numerical and identifier contracts
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("key", ["dy", "csy"])
@pytest.mark.parametrize("boundary", ["negative", "upper"])
def test_ranking_pack_rejects_out_of_range_indices(
    inputs,
    name,
    key,
    boundary,
):

    packed = copy_ranking_pack(inputs, name)

    upper = (
        inputs.index.n_driver_years
        if key == "dy"
        else inputs.index.n_constructor_years
    )

    packed[key][0, 0] = (
        -1 if boundary == "negative" else upper
    )

    reject_ranking_pack(
        inputs,
        name,
        packed,
        f".{key} contains out-of-range state indices.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("position", [(0, 0), (1, 2)])
def test_ranking_pack_rejects_nonfinite_tenure(
    inputs,
    name,
    value,
    position,
):

    packed = copy_ranking_pack(inputs, name)
    packed["tenure"][position] = value

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".tenure contains non-finite values.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("value", [0, -1])
def test_ranking_pack_requires_positive_race_ids(
    inputs,
    name,
    value,
):

    packed = copy_ranking_pack(inputs, name)
    packed["raceId"][0] = value

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".raceId must contain positive identifiers.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("race_ids", [(11, 11), (12, 11)])
def test_ranking_pack_requires_strict_race_order(
    inputs,
    name,
    race_ids,
):

    packed = copy_ranking_pack(inputs, name)
    packed["raceId"][:] = race_ids

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".raceId must be strictly increasing.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("year", [1981, 1996])
def test_ranking_pack_rejects_outside_historical_coverage(
    inputs,
    name,
    year,
):

    packed = copy_ranking_pack(inputs, name)
    packed["year"][0] = year

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".year is outside configured historical coverage.",
    )


# ---------------------------------------------------------------------
# Validity masks, choice masks and padding
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("field_size", [0, 1])
def test_ranking_pack_rejects_undersized_rankings(
    inputs,
    name,
    field_size,
):

    packed = copy_ranking_pack(inputs, name)

    packed["valid"][1, :] = False
    packed["valid"][1, :field_size] = True

    reject_ranking_pack(
        inputs,
        name,
        packed,
        " contains rankings with fewer than two drivers.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_max_field_matches_largest_ranking(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    # Both rankings now have two valid entries, but the
    # declared maximum field size remains three.
    packed["valid"][0, 2] = False

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".max_field disagrees with the largest ranking.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize(
    "mask",
    [(True, False, True), (False, True, True)],
)
def test_ranking_pack_requires_left_aligned_validity(
    inputs,
    name,
    mask,
):

    packed = copy_ranking_pack(inputs, name)
    packed["valid"][1, :] = mask

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".valid must contain left-aligned ranking entries.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize(
    "position",
    [(0, 0), (0, 2), (1, 0), (1, 1), (1, 2)],
)
def test_ranking_pack_requires_exact_choice_mask(
    inputs,
    name,
    position,
):

    packed = copy_ranking_pack(inputs, name)

    packed["choice"][position] = (
        not packed["choice"][position]
    )

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".choice must select the first n-1 valid entries.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize("key", ["dy", "csy", "tenure"])
def test_ranking_pack_requires_zero_padding(
    inputs,
    name,
    key,
):

    packed = copy_ranking_pack(inputs, name)

    assert not packed["valid"][1, 2]

    # Keep the replacement finite and in range.
    packed[key][1, 2] = 1

    reject_ranking_pack(
        inputs,
        name,
        packed,
        f".{key} must contain zero-valued padding.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
@pytest.mark.parametrize(
    "position",
    [(0, 0), (0, 2), (2, 0), (2, 2)],
)
def test_ranking_pack_requires_exact_candidate_mask(
    inputs,
    name,
    position,
):

    packed = copy_ranking_pack(inputs, name)

    packed["candidate_mask"][position] = (
        not packed["candidate_mask"][position]
    )

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".candidate_mask must be exactly upper triangular.",
    )


# ---------------------------------------------------------------------
# Packed state correspondence
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_driver_state_matches_season(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    driver, year = inputs.index.active_driver_years[
        packed["dy"][0, 0]
    ]

    assert year == 1990

    packed["dy"][0, 0] = (
        inputs.index.dy_map[(driver, 1992)]
    )

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".dy disagrees with packed ranking seasons.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_constructor_state_matches_season(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    constructor, year = (
        inputs.index.active_constructor_years[
            packed["csy"][0, 0]
        ]
    )

    assert year == 1990

    packed["csy"][0, 0] = (
        inputs.index.csy_map[(constructor, 1992)]
    )

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".csy disagrees with packed ranking seasons.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_rejects_repeated_driver_identities(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    packed["dy"][0, 1] = packed["dy"][0, 0]

    reject_ranking_pack(
        inputs,
        name,
        packed,
        " contains repeated driver identities in raceId=11.",
    )


# ---------------------------------------------------------------------
# Correspondence with historical source tables
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_race_count_matches_source(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    # Retain only the first complete ranking.
    # The resulting pack is internally valid.
    for key in (
        "dy", "csy", "tenure", "valid", "choice",
        "raceId", "year",
    ):
        packed[key] = packed[key][:1].copy()

    packed["n_races"] = 1

    reject_ranking_pack(
        inputs,
        name,
        packed,
        " race count disagrees with its source table.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_race_order_matches_source(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    # Preserve positivity and strict ordering.
    packed["raceId"] += 100

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".raceId disagrees with source race ordering.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_year_matches_source(inputs, name):

    packed = copy_ranking_pack(inputs, name)

    # Move the first packed race to another valid historical
    # season, keeping its internal state correspondence valid.
    packed["year"][0] = 1992

    for position in range(3):

        driver, _ = inputs.index.active_driver_years[
            packed["dy"][0, position]
        ]

        constructor, _ = (
            inputs.index.active_constructor_years[
                packed["csy"][0, position]
            ]
        )

        packed["dy"][0, position] = (
            inputs.index.dy_map[(driver, 1992)]
        )

        packed["csy"][0, position] = (
            inputs.index.csy_map[(constructor, 1992)]
        )

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".year disagrees with its source table for raceId=11.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_field_size_matches_source(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    # Add the missing third driver to the second ranking.
    # Preserve the declared maximum field size and all masks.
    present = {
        inputs.index.active_driver_years[value][0]
        for value in packed["dy"][1, :2]
    }

    missing = (
        set(inputs.index.unique_drivers) - present
    )

    assert len(missing) == 1

    driver = next(iter(missing))

    packed["dy"][1, 2] = (
        inputs.index.dy_map[(driver, 1992)]
    )

    packed["csy"][1, 2] = (
        inputs.index.csy_map[(10, 1992)]
    )

    packed["tenure"][1, 2] = 0.25
    packed["valid"][1, 2] = True
    packed["choice"][1, 1] = True

    reject_ranking_pack(
        inputs,
        name,
        packed,
        " field size disagrees with its source table for raceId=12.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_driver_order_matches_source(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    # Swap two valid drivers in the same season.
    packed["dy"][0, [0, 1]] = (
        packed["dy"][0, [1, 0]]
    )

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".dy disagrees with source ranking order or values for raceId=11.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_constructor_values_match_source(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    constructor, year = (
        inputs.index.active_constructor_years[
            packed["csy"][0, 0]
        ]
    )

    other = 20 if constructor == 10 else 10

    packed["csy"][0, 0] = (
        inputs.index.csy_map[(other, year)]
    )

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".csy disagrees with source ranking order or values for raceId=11.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_tenure_values_match_source(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    packed["tenure"][0, 0] += 0.125

    reject_ranking_pack(
        inputs,
        name,
        packed,
        ".tenure disagrees with source ranking order or values for raceId=11.",
    )


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_accepts_shuffled_source_rows(
    inputs,
    name,
):

    table_name = PACK_SOURCE_TABLES[name]

    table = copy_observation_table(inputs, table_name)

    table = table.sample(
        frac=1.0,
        random_state=42,
    ).reset_index(drop=True)

    valid = replace_observation_table(
        inputs,
        table_name,
        table,
    )

    # Ranking order is defined by the statistical keys,
    # not by the incidental source DataFrame row order.
    assert valid.validate() is None


@pytest.mark.parametrize("name", PACK_NAMES)
def test_ranking_pack_accepts_independent_array_copies(
    inputs,
    name,
):

    packed = copy_ranking_pack(inputs, name)

    original = getattr(inputs, name)

    for key in PACK_ARRAY_KEYS:

        assert packed[key] is not original[key]

        assert not np.shares_memory(
            packed[key],
            original[key],
        )

    valid = replace(inputs, **{name: packed})

    assert valid.validate() is None


# ---------------------------------------------------------------------
# Validation failure and caller-input integrity
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", PACK_NAMES)
def test_invalid_ranking_pack_preserves_caller_inputs(
    inputs,
    name,
):

    expected = deepcopy(inputs)

    packed = copy_ranking_pack(inputs, name)
    packed["tenure"][0, 0] += 0.125

    invalid = replace(inputs, **{name: packed})
    invalid_expected = deepcopy(invalid)

    assert_rejected(
        invalid,
        ValueError,
        f"{name}.tenure disagrees with source ranking order or values",
    )

    assert_inputs_unchanged(inputs, expected)
    assert_inputs_unchanged(invalid, invalid_expected)

    assert inputs.validate() is None


# ---------------------------------------------------------------------
# Public builder fail-fast behaviour
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "stage, exception_type, message",
    [
        (
            "configuration",
            ValueError,
            "Config.obs_sigma_prior must be finite and strictly positive.",
        ),
        (
            "index",
            ValueError,
            "StateIndex contains no drivers.",
        ),
        (
            "operators",
            TypeError,
            "ModelOperators.L_driver must be a CSR matrix.",
        ),
        (
            "modern",
            ValueError,
            "pace_contrast is missing required columns: ['year'].",
        ),
        (
            "historical",
            ValueError,
            "hist_quali is missing required columns: ['year'].",
        ),
        (
            "qualifying_pack",
            ValueError,
            "hist_q_pack.tenure contains non-finite values.",
        ),
        (
            "race_pack",
            ValueError,
            "hist_race_pack.tenure contains non-finite values.",
        ),
    ],
)
def test_public_builder_rejects_invalid_inputs_before_model(
    inputs,
    monkeypatch,
    stage,
    exception_type,
    message,
):

    expected = deepcopy(inputs)

    if stage == "configuration":

        invalid = replace(
            inputs,
            cfg=replace(inputs.cfg, obs_sigma_prior=0),
        )

    elif stage == "index":

        invalid = replace(
            inputs,
            index=replace(
                inputs.index,
                unique_drivers=[],
            ),
        )

    elif stage == "operators":

        invalid = replace(
            inputs,
            operators=replace(
                inputs.operators,
                L_driver=inputs.operators.L_driver.toarray(),
            ),
        )

    elif stage in ("modern", "historical"):

        name = (
            "pace_contrast"
            if stage == "modern"
            else "hist_quali"
        )

        table = copy_observation_table(inputs, name)
        table = table.drop(columns="year")

        invalid = replace_observation_table(
            inputs,
            name,
            table,
        )

    else:

        name = (
            "hist_q_pack"
            if stage == "qualifying_pack"
            else "hist_race_pack"
        )

        packed = copy_ranking_pack(inputs, name)
        packed["tenure"][0, 0] = np.inf

        invalid = replace(inputs, **{name: packed})

    model_calls = []

    def forbidden_model(*args, **kwargs):

        model_calls.append((args, kwargs))

        pytest.fail(
            "Invalid inputs reached PyMC model construction"
        )

    monkeypatch.setattr(pm, "Model", forbidden_model)

    with pytest.raises(
        exception_type,
        match=re.escape(message),
    ):
        invalid.build()

    assert model_calls == []

    assert_inputs_unchanged(inputs, expected)

    assert inputs.validate() is None


def test_validation_failure_order_is_fail_fast(inputs):

    invalid = replace(
        inputs,
        cfg=replace(inputs.cfg, obs_sigma_prior=0),
        index=None,
        operators=None,
        observations=None,
        hist_q_pack=None,
        hist_race_pack=None,
    )

    assert_rejected(
        invalid,
        ValueError,
        "Config.obs_sigma_prior must be finite and strictly positive.",
    )

    invalid = replace(invalid, cfg=inputs.cfg)

    assert_rejected(
        invalid,
        TypeError,
        "index must be a StateIndex instance.",
    )

    invalid = replace(invalid, index=inputs.index)

    assert_rejected(
        invalid,
        TypeError,
        "operators must be a ModelOperators instance.",
    )

    invalid = replace(invalid, operators=inputs.operators)

    assert_rejected(
        invalid,
        TypeError,
        "observations must be an IndexedObservations instance.",
    )

    invalid = replace(
        invalid,
        observations=inputs.observations,
    )

    assert_rejected(
        invalid,
        TypeError,
        "hist_q_pack must be a ranking pack dictionary.",
    )

    invalid = replace(
        invalid,
        hist_q_pack=inputs.hist_q_pack,
    )

    assert_rejected(
        invalid,
        TypeError,
        "hist_race_pack must be a ranking pack dictionary.",
    )

    valid = replace(
        invalid,
        hist_race_pack=inputs.hist_race_pack,
    )

    assert valid.validate() is None



# ---------------------------------------------------------------------
# Public builder orchestration and model context management
# ---------------------------------------------------------------------


EXPECTED_NAMED_VARIABLES = (
    "sigma_driver_base",
    "theta_z",
    "sigma_driver_drift",
    "drift_z",
    "alpha_dy",
    "sigma_car",
    "car_z",
    "car_csy",
    "gamma_tenure",
    "sigma_pace_contrast",
    "sigma_pace_level",
    "sigma_q_contrast",
    "sigma_q_level",
    "tau_hist_quali",
    "tau_hist_race",
    "like_pace_contrast",
    "like_pace_level",
    "like_q_contrast",
    "like_q_level",
    "like_hist_quali",
    "like_hist_race",
)

EXPECTED_FREE_VARIABLES = (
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

EXPECTED_DETERMINISTICS = (
    "alpha_dy",
    "car_csy",
)

EXPECTED_OBSERVED_VARIABLES = (
    "like_pace_contrast",
    "like_pace_level",
    "like_q_contrast",
    "like_q_level",
)

EXPECTED_POTENTIALS = (
    "like_hist_quali",
    "like_hist_race",
)

EXPECTED_ORCHESTRATION = (
    "validate_model_inputs",
    "_build_driver_priors",
    "_build_driver_latent_states",
    "alpha_dy",
    "_build_constructor_priors",
    "_build_constructor_latent_states",
    "car_csy",
    "_build_likelihood_priors",
    "_build_modern_likelihoods",
    "_build_historical_likelihoods",
)

ORCHESTRATION_HELPERS = (
    "_build_driver_priors",
    "_build_driver_latent_states",
    "_build_constructor_priors",
    "_build_constructor_latent_states",
    "_build_likelihood_priors",
    "_build_modern_likelihoods",
    "_build_historical_likelihoods",
)


class InjectedBuilderError(RuntimeError):
    """Controlled failure during public model construction."""


def current_model_context():

    return pm.Model.get_context(error_if_none=False)


def assert_model_registration(model):

    assert isinstance(model, pm.Model)

    assert (
        tuple(model.named_vars)
        == EXPECTED_NAMED_VARIABLES
    )

    categories = (
        (model.free_RVs, EXPECTED_FREE_VARIABLES),
        (model.deterministics, EXPECTED_DETERMINISTICS),
        (model.observed_RVs, EXPECTED_OBSERVED_VARIABLES),
        (model.potentials, EXPECTED_POTENTIALS),
    )

    for variables, expected_names in categories:

        assert (
            tuple(variable.name for variable in variables)
            == expected_names
        )

        for variable in variables:

            assert (
                model.named_vars[variable.name]
                is variable
            )

    assert len(model.value_vars) == 13

    assert len(model.rvs_to_values) == 17

    assert len(model.values_to_rvs) == 17

    for rv in model.free_RVs:

        value = model.rvs_to_values[rv]

        assert model.values_to_rvs[value] is rv

        assert any(
            value is registered
            for registered in model.value_vars
        )


@pytest.fixture
def orchestration_trace(inputs, monkeypatch):
    """Record real helper calls without changing their results."""

    import pantheon.model.builder as builder

    trace = []
    models = []
    returned = {}

    original_validation = builder.validate_model_inputs

    def validate(*args, **kwargs):

        trace.append("validate_model_inputs")

        assert current_model_context() is None

        assert len(args) == 5

        expected = (
            inputs.observations,
            inputs.index,
            inputs.operators,
            inputs.hist_q_pack,
            inputs.hist_race_pack,
        )

        for actual, wanted in zip(args, expected):
            assert actual is wanted

        assert set(kwargs) == {"cfg"}
        assert kwargs["cfg"] is inputs.cfg

        result = original_validation(*args, **kwargs)

        assert result is None

        return result

    monkeypatch.setattr(
        builder,
        "validate_model_inputs",
        validate,
    )

    def wrap_helper(name):

        original = getattr(builder, name)

        def wrapped(*args, **kwargs):

            trace.append(name)

            model = current_model_context()

            assert isinstance(model, pm.Model)

            if not models:
                models.append(model)

            assert model is models[0]

            if name == "_build_driver_priors":

                expected_args = (
                    inputs.index,
                    inputs.operators,
                )

                expected_kwargs = {"cfg": inputs.cfg}

            elif name == "_build_driver_latent_states":

                base, theta, drift_scale, drift = (
                    returned["_build_driver_priors"]
                )

                expected_args = (
                    theta,
                    drift,
                    base,
                    drift_scale,
                    inputs.index,
                    inputs.operators,
                )

                expected_kwargs = {}

            elif name == "_build_constructor_priors":

                expected_args = (inputs.index,)

                expected_kwargs = {"cfg": inputs.cfg}

            elif name == "_build_constructor_latent_states":

                sigma, car = (
                    returned["_build_constructor_priors"]
                )

                expected_args = (
                    car,
                    sigma,
                    inputs.operators,
                )

                expected_kwargs = {}

            elif name == "_build_likelihood_priors":

                expected_args = ()

                expected_kwargs = {"cfg": inputs.cfg}

            elif name == "_build_modern_likelihoods":

                priors = returned["_build_likelihood_priors"]

                expected_args = (
                    inputs.observations,
                    returned["alpha_dy"],
                    returned["car_csy"],
                    *priors[:5],
                )

                expected_kwargs = {"cfg": inputs.cfg}

            elif name == "_build_historical_likelihoods":

                priors = returned["_build_likelihood_priors"]

                expected_args = (
                    inputs.hist_q_pack,
                    inputs.hist_race_pack,
                    returned["alpha_dy"],
                    returned["car_csy"],
                    priors[0],
                    priors[5],
                    priors[6],
                )

                expected_kwargs = {}

            else:
                pytest.fail(f"Unexpected helper: {name}")

            assert len(args) == len(expected_args)

            for actual, expected in zip(args, expected_args):
                assert actual is expected

            assert kwargs.keys() == expected_kwargs.keys()

            for key, expected in expected_kwargs.items():
                assert kwargs[key] is expected

            result = original(*args, **kwargs)

            returned[name] = result

            return result

        return wrapped

    for name in ORCHESTRATION_HELPERS:

        monkeypatch.setattr(
            builder,
            name,
            wrap_helper(name),
        )

    original_deterministic = pm.Deterministic

    def deterministic(name, expression, *args, **kwargs):

        trace.append(name)

        assert name in EXPECTED_DETERMINISTICS

        helper_name = {
            "alpha_dy": "_build_driver_latent_states",
            "car_csy": "_build_constructor_latent_states",
        }[name]

        assert expression is returned[helper_name]

        assert current_model_context() is models[0]

        result = original_deterministic(
            name,
            expression,
            *args,
            **kwargs,
        )

        returned[name] = result

        return result

    monkeypatch.setattr(
        pm,
        "Deterministic",
        deterministic,
    )

    def forbidden_combined_latents(*args, **kwargs):

        pytest.fail(
            "Public builder called the combined latent wrapper"
        )

    monkeypatch.setattr(
        builder,
        "_build_latent_states",
        forbidden_combined_latents,
    )

    return trace, models, returned


def test_public_builder_orchestration(
    inputs,
    orchestration_trace,
):

    trace, models, returned = orchestration_trace

    expected = deepcopy(inputs)

    assert current_model_context() is None

    model = inputs.build()

    assert tuple(trace) == EXPECTED_ORCHESTRATION

    assert len(models) == 1
    assert model is models[0]

    assert (
        model.named_vars["alpha_dy"]
        is returned["alpha_dy"]
    )

    assert (
        model.named_vars["car_csy"]
        is returned["car_csy"]
    )

    assert_model_registration(model)

    assert current_model_context() is None

    assert_inputs_unchanged(inputs, expected)


# ---------------------------------------------------------------------
# Unmocked synthetic production model construction
# ---------------------------------------------------------------------


def test_public_builder_returns_complete_model(inputs):

    assert current_model_context() is None

    model = inputs.build()

    assert_model_registration(model)

    assert current_model_context() is None


def test_public_builder_preserves_caller_inputs(inputs):

    expected = deepcopy(inputs)

    model = inputs.build()

    assert_model_registration(model)

    assert_inputs_unchanged(inputs, expected)


def test_public_builder_constructs_independent_models(inputs):

    expected = deepcopy(inputs)

    first = inputs.build()
    second = inputs.build()

    assert first is not second

    assert_model_registration(first)
    assert_model_registration(second)

    for name in EXPECTED_NAMED_VARIABLES:

        assert (
            first.named_vars[name]
            is not second.named_vars[name]
        )

    for left, right in zip(
        first.value_vars,
        second.value_vars,
    ):

        assert left.name == right.name
        assert left is not right

    assert current_model_context() is None

    assert_inputs_unchanged(inputs, expected)


# ---------------------------------------------------------------------
# Exception propagation and actual PyMC context cleanup
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "stage",
    ORCHESTRATION_HELPERS,
)
def test_public_builder_helper_failure_restores_context(
    inputs,
    monkeypatch,
    stage,
):

    import pantheon.model.builder as builder

    expected = deepcopy(inputs)

    error = InjectedBuilderError(stage)

    original = getattr(builder, stage)

    seen = []

    def fail(*args, **kwargs):

        model = current_model_context()

        assert isinstance(model, pm.Model)

        seen.append(model)

        raise error

    assert current_model_context() is None

    with monkeypatch.context() as patch:

        patch.setattr(builder, stage, fail)

        with pytest.raises(InjectedBuilderError) as caught:
            inputs.build()

        assert caught.value is error

        assert len(seen) == 1

        assert current_model_context() is None

        assert_inputs_unchanged(inputs, expected)

    assert getattr(builder, stage) is original

    recovered = inputs.build()

    assert recovered is not seen[0]

    assert_model_registration(recovered)

    assert current_model_context() is None

    assert_inputs_unchanged(inputs, expected)


@pytest.mark.parametrize(
    "stage",
    EXPECTED_DETERMINISTICS,
)
def test_public_builder_deterministic_failure_restores_context(
    inputs,
    monkeypatch,
    stage,
):

    expected = deepcopy(inputs)

    error = InjectedBuilderError(stage)

    original = pm.Deterministic

    seen = []

    def fail(name, *args, **kwargs):

        if name == stage:

            model = current_model_context()

            assert isinstance(model, pm.Model)

            seen.append(model)

            raise error

        return original(name, *args, **kwargs)

    assert current_model_context() is None

    with monkeypatch.context() as patch:

        patch.setattr(pm, "Deterministic", fail)

        with pytest.raises(InjectedBuilderError) as caught:
            inputs.build()

        assert caught.value is error

        assert len(seen) == 1

        assert current_model_context() is None

        assert_inputs_unchanged(inputs, expected)

    assert pm.Deterministic is original

    recovered = inputs.build()

    assert recovered is not seen[0]

    assert_model_registration(recovered)

    assert current_model_context() is None

    assert_inputs_unchanged(inputs, expected)


def test_public_builder_validation_exception_propagates(
    inputs,
    monkeypatch,
):

    import pantheon.model.builder as builder

    expected = deepcopy(inputs)

    error = InjectedBuilderError("validation")

    original_model_class = pm.Model

    calls = []

    def fail_validation(*args, **kwargs):

        calls.append("validation")

        assert original_model_class.get_context(
            error_if_none=False,
        ) is None

        raise error

    def forbidden_model(*args, **kwargs):

        pytest.fail(
            "Model construction followed failed validation"
        )

    assert current_model_context() is None

    with monkeypatch.context() as patch:

        patch.setattr(
            builder,
            "validate_model_inputs",
            fail_validation,
        )

        patch.setattr(pm, "Model", forbidden_model)

        with pytest.raises(InjectedBuilderError) as caught:
            inputs.build()

        assert caught.value is error

    assert calls == ["validation"]

    assert current_model_context() is None

    assert_inputs_unchanged(inputs, expected)

    recovered = inputs.build()

    assert_model_registration(recovered)

    assert current_model_context() is None


# ---------------------------------------------------------------------
# Existing PyMC parent-context semantics
# ---------------------------------------------------------------------


def test_public_builder_restores_existing_parent_context(inputs):

    expected = deepcopy(inputs)

    assert current_model_context() is None

    with pm.Model() as outer:

        marker = pm.Normal("outer_marker")

        assert current_model_context() is outer

        model = inputs.build()

        assert model is not outer

        assert model.parent is outer

        assert current_model_context() is outer

        assert_model_registration(model)

        assert outer.named_vars["outer_marker"] is marker

        for name in EXPECTED_NAMED_VARIABLES:

            assert (
                outer.named_vars[name]
                is model.named_vars[name]
            )

    assert current_model_context() is None

    assert_inputs_unchanged(inputs, expected)


def test_public_builder_failure_restores_existing_parent_context(
    inputs,
    monkeypatch,
):

    import pantheon.model.builder as builder

    expected = deepcopy(inputs)

    error = InjectedBuilderError("historical likelihoods")

    seen = []

    def fail(*args, **kwargs):

        model = current_model_context()

        assert isinstance(model, pm.Model)

        seen.append(model)

        raise error

    assert current_model_context() is None

    with pm.Model() as outer:

        marker = pm.Normal("outer_marker")

        with monkeypatch.context() as patch:

            patch.setattr(
                builder,
                "_build_historical_likelihoods",
                fail,
            )

            with pytest.raises(InjectedBuilderError) as caught:
                inputs.build()

            assert caught.value is error

            assert len(seen) == 1

            assert seen[0].parent is outer

            assert current_model_context() is outer

            assert outer.named_vars["outer_marker"] is marker

        # PyMC restores the active context but does not
        # transactionally roll back parent registrations.
        # Do not rebuild inside this partially populated parent.

    assert current_model_context() is None

    assert_inputs_unchanged(inputs, expected)

    recovered = inputs.build()

    assert_model_registration(recovered)

    assert current_model_context() is None



@pytest.mark.parametrize(
    "name",
    (
        "pace_contrast",
        "pace_level",
        "q_contrast",
        "q1_level",
    ),
)
@pytest.mark.parametrize(
    "weight",
    (
        np.nextafter(
            np.float64(0.0),
            np.float64(1.0),
        ),
        np.finfo(np.float64).tiny,
        np.float64(1.0),
        np.finfo(np.float64).max,
    ),
    ids=(
        "smallest_positive_subnormal",
        "smallest_positive_normal",
        "unit_weight",
        "largest_finite",
    ),
)
def test_modern_observation_weight_float64_boundaries(
    inputs,
    name,
    weight,
):
    """Accept finite positive float64 observation-weight boundaries."""

    original_before = deepcopy(inputs)

    table = copy_observation_table(
        inputs,
        name,
    )

    table["weight"] = np.full(
        len(table),
        weight,
        dtype=np.float64,
    )

    assert table["weight"].dtype == np.dtype(
        np.float64
    )

    actual_weights = table["weight"].to_numpy()

    np.testing.assert_array_equal(
        actual_weights,
        np.full(
            len(table),
            weight,
            dtype=np.float64,
        ),
        strict=True,
    )

    with np.errstate(
        divide="raise",
        invalid="raise",
        over="raise",
    ):
        fixed_scale = (
            1.0 / np.sqrt(actual_weights)
        )

    assert fixed_scale.dtype == np.dtype(
        np.float64
    )

    assert np.all(np.isfinite(fixed_scale))
    assert np.all(fixed_scale > 0.0)

    modified = replace_observation_table(
        inputs,
        name,
        table,
    )

    modified_before = deepcopy(modified)

    assert modified.validate() is None
    assert modified.validate() is None

    assert_inputs_unchanged(
        modified,
        modified_before,
    )

    assert_inputs_unchanged(
        inputs,
        original_before,
    )
