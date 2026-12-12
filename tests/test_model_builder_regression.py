"""Frozen Round 21 regression tests for the public joint model builder.

Reconstruct the complete statistical inputs using the public modular
interfaces and compare them against the original notebook benchmarks.

These tests do not refresh data, execute the notebook, regenerate
benchmarks, or perform posterior sampling.
"""

import hashlib
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from pantheon.config import (
    Config,
    ProjectPaths,
    live_config,
)
from pantheon.features.builder import (
    FEATURE_TABLE_NAMES,
    FeatureTables,
)
from pantheon.model.builder import (
    build_joint_model,
    validate_model_inputs,
)
from pantheon.model.indexing import (
    IndexedObservations,
    StateIndex,
    attach_model_indices,
    build_centering_weights,
    build_state_index,
)
from pantheon.model.operators import (
    ModelOperators,
    build_model_operators,
)
from pantheon.model.rankings import pack_rankings


PATHS = ProjectPaths.discover()

ROOT = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
    / "deterministic_inputs"
)

REFERENCE_YEAR = 2026

LATENT_ATOL = 1e-12
LOGP_ATOL = 1e-8
RTOL = 0.0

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

INDEXED_NAMES = MODERN_NAMES + HISTORICAL_NAMES

DEFERRED_COLUMNS = {
    **{
        name: ["dy_a", "dy_b", "csy"]
        for name in MODERN_NAMES
    },
    **{
        name: ["dy", "csy"]
        for name in HISTORICAL_NAMES
    },
}

FEATURE_SHAPES = {
    "df_pace": (11381, 10),
    "df_quali": (21076, 10),
    "driver_event_cov": (27610, 3),
    "pace_contrast": (5258, 13),
    "pace_level": (5258, 13),
    "q_contrast": (9427, 14),
    "q1_level": (5159, 14),
    "hist_quali": (5726, 12),
    "hist_race": (2490, 13),
}

EXPECTED_CONFIG = {
    "ceiling_year": 2026,
    "student_t_nu": 4,
    "obs_sigma_prior": 0.75,
    "gamma_tenure_sigma": 0.15,
    "sigma_driver_base_prior": 0.75,
    "sigma_driver_drift_prior": 0.25,
    "sigma_car_prior": 0.75,
    "rho_driver": 0.85,
    "hist_quali_tau_median": 1.5,
    "hist_race_tau_median": 2.0,
    "hist_tau_log_sigma": 0.5,
}

INDEX_FIELDS = (
    "active_driver_years",
    "dy_map",
    "unique_drivers",
    "d_map",
    "dy_to_driver",
    "active_constructor_years",
    "csy_map",
)

INDEX_DIMENSIONS = {
    "n_drivers": 259,
    "n_driver_years": 1244,
    "n_driver_transitions": 985,
    "n_constructor_years": 555,
}

OPERATOR_SPECS = {
    "L_driver": ((1244, 985), 4946),
    "P_driver": ((1244, 1244), 36076),
    "P_car": ((555, 555), 7169),
}

PACK_SPECS = {
    "hist_q_pack": {
        "table": "hist_quali",
        "n_races": 224,
        "max_field": 28,
        "valid": 5726,
        "choice": 5502,
        "padding": 546,
    },
    "hist_race_pack": {
        "table": "hist_race",
        "n_races": 205,
        "max_field": 20,
        "valid": 2490,
        "choice": 2285,
        "padding": 1610,
    },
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

PACK_SCALARS = ("n_races", "max_field")

PACK_KEYS = (*PACK_DTYPES, *PACK_SCALARS)

pytestmark = pytest.mark.skipif(
    not ROOT.is_dir(),
    reason="Local Round 21 deterministic benchmarks unavailable.",
)


@dataclass(frozen=True, eq=False)
class FrozenBuilderInputs:
    """Complete reconstructed inputs to the public builder."""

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


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def directory_hashes(directory):
    return {
        path.relative_to(directory).as_posix(): sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def require_file(path):
    assert path.is_file(), f"Missing frozen artifact: {path}"
    return path


def assert_exact_frame(actual, expected):
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_like=False,
    )


def assert_exact_csr(actual, expected):
    assert sp.isspmatrix_csr(actual)
    assert sp.isspmatrix_csr(expected)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.nnz == expected.nnz

    for attribute in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(
            getattr(actual, attribute),
            getattr(expected, attribute),
            strict=True,
        )


def assert_exact_pack(actual, expected):
    assert set(actual) == set(PACK_KEYS)
    assert set(expected) == set(PACK_KEYS)

    for key in PACK_DTYPES:
        np.testing.assert_array_equal(
            actual[key],
            expected[key],
            strict=True,
        )

    for key in PACK_SCALARS:
        assert type(actual[key]) is type(expected[key])
        assert actual[key] == expected[key]


def assert_inputs_unchanged(actual, expected):
    assert actual.cfg == expected.cfg

    for name in INDEX_FIELDS:
        left = getattr(actual.index, name)
        right = getattr(expected.index, name)

        if isinstance(right, np.ndarray):
            np.testing.assert_array_equal(
                left,
                right,
                strict=True,
            )
        else:
            assert left == right

    for name in INDEXED_NAMES:
        assert_exact_frame(
            getattr(actual.observations, name),
            getattr(expected.observations, name),
        )

    for name in OPERATOR_SPECS:
        assert_exact_csr(
            getattr(actual.operators, name),
            getattr(expected.operators, name),
        )

    for name in PACK_SPECS:
        assert_exact_pack(
            getattr(actual, name),
            getattr(expected, name),
        )


def load_reference_pack(name):
    path = require_file(
        ROOT / "rankings" / f"{name}.npz"
    )

    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(PACK_KEYS)

        result = {}

        for key in PACK_DTYPES:
            result[key] = archive[key].copy()

        for key in PACK_SCALARS:
            value = archive[key]

            assert value.shape == ()
            assert value.dtype == np.int64

            result[key] = int(value.item())

    return result


@pytest.fixture(scope="module", autouse=True)
def protect_benchmarks():
    before = directory_hashes(ROOT)

    assert len(before) == 34

    yield

    assert directory_hashes(ROOT) == before


@pytest.fixture(scope="module")
def frozen_config():
    return live_config(
        PATHS,
        live_year=REFERENCE_YEAR,
    )


@pytest.fixture(scope="module")
def reference_features():
    result = {
        name: pd.read_pickle(
            require_file(
                ROOT / "features" / f"{name}.pkl"
            )
        )
        for name in FEATURE_TABLE_NAMES
    }

    before = {
        name: table.copy(deep=True)
        for name, table in result.items()
    }

    yield result

    for name, expected in before.items():
        assert_exact_frame(result[name], expected)


@pytest.fixture(scope="module")
def frozen_features(reference_features):
    tables = {}

    for name, reference in reference_features.items():
        deferred = DEFERRED_COLUMNS.get(name, [])

        if deferred:
            tables[name] = reference.drop(
                columns=deferred,
            )
        else:
            tables[name] = reference.copy(deep=True)

    result = FeatureTables(**tables)

    before = {
        name: table.copy(deep=True)
        for name, table in result.as_dict().items()
    }

    yield result

    for name, expected in before.items():
        assert_exact_frame(
            result.as_dict()[name],
            expected,
        )


@pytest.fixture(scope="module")
def frozen_index(frozen_features):
    return build_state_index(frozen_features)


@pytest.fixture(scope="module")
def frozen_weights(frozen_features, frozen_index):
    result = build_centering_weights(
        frozen_features,
        frozen_index,
    )

    before = deepcopy(result)

    yield result

    for name in ("dy_weight", "csy_weight"):
        np.testing.assert_array_equal(
            getattr(result, name),
            getattr(before, name),
            strict=True,
        )


@pytest.fixture(scope="module")
def frozen_observations(frozen_features, frozen_index):
    return attach_model_indices(
        frozen_features,
        frozen_index,
    )


@pytest.fixture(scope="module")
def frozen_operators(
    frozen_index,
    frozen_weights,
    frozen_config,
):
    return build_model_operators(
        frozen_index,
        frozen_weights,
        rho=frozen_config.rho_driver,
    )


@pytest.fixture(scope="module")
def frozen_packs(frozen_observations):
    return {
        name: pack_rankings(
            getattr(frozen_observations, spec["table"])
        )
        for name, spec in PACK_SPECS.items()
    }


@pytest.fixture(scope="module")
def reference_states():
    return {
        name: pd.read_csv(
            require_file(
                ROOT / "index" / f"{name}.csv"
            )
        )
        for name in (
            "driver_states",
            "constructor_states",
            "drivers",
        )
    }


@pytest.fixture(scope="module")
def reference_operators():
    return {
        name: sp.load_npz(
            require_file(
                ROOT / "operators" / f"{name}.npz"
            )
        )
        for name in OPERATOR_SPECS
    }


@pytest.fixture(scope="module")
def reference_packs():
    return {
        name: load_reference_pack(name)
        for name in PACK_SPECS
    }


@pytest.fixture(scope="module")
def frozen_inputs(
    frozen_observations,
    frozen_index,
    frozen_operators,
    frozen_packs,
    frozen_config,
):
    result = FrozenBuilderInputs(
        observations=frozen_observations,
        index=frozen_index,
        operators=frozen_operators,
        hist_q_pack=frozen_packs["hist_q_pack"],
        hist_race_pack=frozen_packs["hist_race_pack"],
        cfg=frozen_config,
    )

    before = deepcopy(result)

    yield result

    assert_inputs_unchanged(result, before)


def test_frozen_benchmark_manifest():
    manifest = pd.read_csv(
        require_file(ROOT / "checksums.csv")
    )

    assert tuple(manifest.columns) == (
        "file",
        "sha256",
        "bytes",
    )

    assert len(manifest) == 33
    assert manifest["file"].is_unique

    expected_files = set()

    for row in manifest.itertuples(index=False):
        path = require_file(ROOT / row.file)

        expected_files.add(
            path.relative_to(ROOT).as_posix()
        )

        assert path.stat().st_size == int(row.bytes)
        assert sha256(path) == row.sha256

    assert len(expected_files) == 33

    actual_files = set(directory_hashes(ROOT))

    assert actual_files == (
        expected_files | {"checksums.csv"}
    )


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_CONFIG),
)
def test_frozen_configuration(frozen_config, name):
    actual = getattr(frozen_config, name)
    expected = EXPECTED_CONFIG[name]

    assert type(actual) is type(expected)
    assert actual == expected


def test_frozen_feature_inventory(reference_features):
    assert set(reference_features) == set(FEATURE_SHAPES)
    assert len(reference_features) == 9


@pytest.mark.parametrize(
    "name",
    tuple(FEATURE_SHAPES),
)
def test_frozen_feature_reconstruction(
    name,
    reference_features,
    frozen_features,
):
    reference = reference_features[name]
    actual = frozen_features.as_dict()[name]

    assert reference.shape == FEATURE_SHAPES[name]

    deferred = DEFERRED_COLUMNS.get(name, [])

    if deferred:
        expected = reference.drop(columns=deferred)

        assert not set(deferred).intersection(
            actual.columns
        )
    else:
        expected = reference

    assert actual is not reference

    assert_exact_frame(actual, expected)


@pytest.mark.parametrize(
    "name",
    tuple(INDEX_DIMENSIONS),
)
def test_frozen_state_dimensions(frozen_index, name):
    assert getattr(frozen_index, name) == (
        INDEX_DIMENSIONS[name]
    )


def test_frozen_unique_drivers(
    frozen_index,
    reference_states,
):
    reference = reference_states["drivers"]

    np.testing.assert_array_equal(
        reference["driver_index"].to_numpy(),
        np.arange(259, dtype=np.int64),
        strict=True,
    )

    expected = reference["driver"].tolist()

    assert frozen_index.unique_drivers == expected


def test_frozen_driver_map(
    frozen_index,
    reference_states,
):
    reference = reference_states["drivers"]

    expected = dict(
        zip(
            reference["driver"],
            reference["driver_index"],
        )
    )

    assert frozen_index.d_map == expected


def test_frozen_driver_year_states(
    frozen_index,
    reference_states,
):
    reference = reference_states["driver_states"]

    np.testing.assert_array_equal(
        reference["state_index"].to_numpy(),
        np.arange(1244, dtype=np.int64),
        strict=True,
    )

    expected = list(
        zip(reference["driver"], reference["year"])
    )

    assert frozen_index.active_driver_years == expected


def test_frozen_driver_year_map(
    frozen_index,
    reference_states,
):
    reference = reference_states["driver_states"]

    expected = {
        (row.driver, row.year): row.state_index
        for row in reference.itertuples(index=False)
    }

    assert frozen_index.dy_map == expected


def test_frozen_driver_mapping(frozen_index):
    expected = np.load(
        require_file(
            ROOT / "index" / "dy_to_driver.npy"
        ),
        allow_pickle=False,
    )

    assert expected.shape == (1244,)
    assert expected.dtype == np.int64

    np.testing.assert_array_equal(
        frozen_index.dy_to_driver,
        expected,
        strict=True,
    )


def test_frozen_constructor_year_states(
    frozen_index,
    reference_states,
):
    reference = reference_states["constructor_states"]

    np.testing.assert_array_equal(
        reference["state_index"].to_numpy(),
        np.arange(555, dtype=np.int64),
        strict=True,
    )

    expected = list(
        zip(
            reference["constructorId"],
            reference["year"],
        )
    )

    assert (
        frozen_index.active_constructor_years
        == expected
    )


def test_frozen_constructor_year_map(
    frozen_index,
    reference_states,
):
    reference = reference_states["constructor_states"]

    expected = {
        (row.constructorId, row.year): row.state_index
        for row in reference.itertuples(index=False)
    }

    assert frozen_index.csy_map == expected


@pytest.mark.parametrize(
    "name",
    INDEXED_NAMES,
)
def test_frozen_indexed_observations(
    name,
    frozen_observations,
    reference_features,
):
    actual = getattr(frozen_observations, name)
    expected = reference_features[name]

    assert actual.shape == FEATURE_SHAPES[name]

    assert_exact_frame(actual, expected)


def test_frozen_observation_counts(frozen_observations):
    assert (
        frozen_observations.n_modern_observations
        == 25102
    )

    assert (
        frozen_observations.n_historical_rankings
        == 8216
    )

    assert (
        frozen_observations.n_likelihood_input_rows
        == 33318
    )


@pytest.mark.parametrize(
    "name",
    tuple(OPERATOR_SPECS),
)
def test_frozen_sparse_operators(
    name,
    frozen_operators,
    reference_operators,
):
    actual = getattr(frozen_operators, name)
    expected = reference_operators[name]

    shape, nnz = OPERATOR_SPECS[name]

    assert actual.shape == shape
    assert actual.nnz == nnz
    assert actual.dtype == np.float64

    assert_exact_csr(actual, expected)

    np.testing.assert_array_equal(
        actual.toarray(),
        expected.toarray(),
        strict=True,
    )


def test_frozen_operator_total_nnz(frozen_operators):
    assert frozen_operators.total_nnz == 48191


@pytest.mark.parametrize(
    "name",
    tuple(PACK_SPECS),
)
def test_frozen_pack_inventory(
    name,
    frozen_packs,
    reference_packs,
):
    assert set(frozen_packs[name]) == set(PACK_KEYS)
    assert set(reference_packs[name]) == set(PACK_KEYS)


@pytest.mark.parametrize(
    "name",
    tuple(PACK_SPECS),
)
@pytest.mark.parametrize(
    "key",
    PACK_KEYS,
)
def test_frozen_pack_entries(
    name,
    key,
    frozen_packs,
    reference_packs,
):
    actual = frozen_packs[name][key]
    expected = reference_packs[name][key]

    if key in PACK_SCALARS:
        assert type(actual) is int
        assert type(expected) is int
        assert actual == expected
    else:
        assert actual.dtype == PACK_DTYPES[key]

        np.testing.assert_array_equal(
            actual,
            expected,
            strict=True,
        )


@pytest.mark.parametrize(
    "name",
    tuple(PACK_SPECS),
)
def test_frozen_pack_dimensions_and_counts(
    name,
    frozen_packs,
):
    pack = frozen_packs[name]
    spec = PACK_SPECS[name]

    n_races = spec["n_races"]
    max_field = spec["max_field"]

    assert pack["n_races"] == n_races
    assert pack["max_field"] == max_field

    for key in (
        "dy",
        "csy",
        "tenure",
        "valid",
        "choice",
    ):
        assert pack[key].shape == (
            n_races,
            max_field,
        )

    assert pack["candidate_mask"].shape == (
        max_field,
        max_field,
    )

    assert pack["raceId"].shape == (n_races,)
    assert pack["year"].shape == (n_races,)

    assert int(pack["valid"].sum()) == spec["valid"]
    assert int(pack["choice"].sum()) == spec["choice"]

    assert int((~pack["valid"]).sum()) == (
        spec["padding"]
    )


def test_frozen_total_historical_rankings(frozen_packs):
    assert sum(
        pack["n_races"]
        for pack in frozen_packs.values()
    ) == 429


def test_frozen_public_validation(frozen_inputs):
    before = deepcopy(frozen_inputs)

    assert frozen_inputs.validate() is None

    assert_inputs_unchanged(
        frozen_inputs,
        before,
    )


def test_frozen_public_validation_repeatability(
    frozen_inputs,
):
    before = deepcopy(frozen_inputs)

    for _ in range(2):
        assert frozen_inputs.validate() is None

        assert_inputs_unchanged(
            frozen_inputs,
            before,
        )



# ---------------------------------------------------------------------
# Frozen joint model structural regression
# ---------------------------------------------------------------------

EXPECTED_FREE_RVS = (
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

EXPECTED_OBSERVED_RVS = (
    "like_pace_contrast",
    "like_pace_level",
    "like_q_contrast",
    "like_q_level",
)

EXPECTED_POTENTIALS = (
    "like_hist_quali",
    "like_hist_race",
)

EXPECTED_NAMED_VARS = (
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

EXPECTED_VALUE_SHAPES = {
    "sigma_driver_base_log__": (),
    "theta_z": (259,),
    "sigma_driver_drift_log__": (),
    "drift_z": (985,),
    "sigma_car_log__": (),
    "car_z": (555,),
    "gamma_tenure_log__": (),
    "sigma_pace_contrast_log__": (),
    "sigma_pace_level_log__": (),
    "sigma_q_contrast_log__": (),
    "sigma_q_level_log__": (),
    "tau_hist_quali_log__": (),
    "tau_hist_race_log__": (),
}

EXPECTED_DISTRIBUTIONS = {
    "sigma_driver_base": "HalfNormal",
    "theta_z": "Normal",
    "sigma_driver_drift": "HalfNormal",
    "drift_z": "Normal",
    "sigma_car": "HalfNormal",
    "car_z": "Normal",
    "gamma_tenure": "HalfNormal",
    "sigma_pace_contrast": "HalfNormal",
    "sigma_pace_level": "HalfNormal",
    "sigma_q_contrast": "HalfNormal",
    "sigma_q_level": "HalfNormal",
    "tau_hist_quali": "LogNormal",
    "tau_hist_race": "LogNormal",
    "like_pace_contrast": "StudentT",
    "like_pace_level": "StudentT",
    "like_q_contrast": "StudentT",
    "like_q_level": "StudentT",
}

UNTRANSFORMED_RVS = (
    "theta_z",
    "drift_z",
    "car_z",
)

EXPECTED_OBSERVED_TABLES = {
    "like_pace_contrast": "pace_contrast",
    "like_pace_level": "pace_level",
    "like_q_contrast": "q_contrast",
    "like_q_level": "q1_level",
}

EXPECTED_VECTOR_LENGTHS = {
    "theta_z": 259,
    "drift_z": 985,
    "car_z": 555,
    "like_pace_contrast": 5258,
    "like_pace_level": 5258,
    "like_q_contrast": 9427,
    "like_q_level": 5159,
}

DRIVER_PRIOR_DEPENDENCIES = frozenset({
    "sigma_driver_base",
    "theta_z",
    "sigma_driver_drift",
    "drift_z",
})

CONSTRUCTOR_PRIOR_DEPENDENCIES = frozenset({
    "sigma_car",
    "car_z",
})

EXPECTED_FREE_DEPENDENCIES = {
    "alpha_dy": DRIVER_PRIOR_DEPENDENCIES,

    "car_csy": CONSTRUCTOR_PRIOR_DEPENDENCIES,

    "like_pace_contrast": (
        DRIVER_PRIOR_DEPENDENCIES
        | {
            "gamma_tenure",
            "sigma_pace_contrast",
        }
    ),

    "like_pace_level": (
        DRIVER_PRIOR_DEPENDENCIES
        | CONSTRUCTOR_PRIOR_DEPENDENCIES
        | {
            "gamma_tenure",
            "sigma_pace_level",
        }
    ),

    "like_q_contrast": (
        DRIVER_PRIOR_DEPENDENCIES
        | {
            "gamma_tenure",
            "sigma_q_contrast",
        }
    ),

    "like_q_level": (
        DRIVER_PRIOR_DEPENDENCIES
        | CONSTRUCTOR_PRIOR_DEPENDENCIES
        | {
            "gamma_tenure",
            "sigma_q_level",
        }
    ),

    "like_hist_quali": (
        DRIVER_PRIOR_DEPENDENCIES
        | CONSTRUCTOR_PRIOR_DEPENDENCIES
        | {
            "gamma_tenure",
            "tau_hist_quali",
        }
    ),

    "like_hist_race": (
        DRIVER_PRIOR_DEPENDENCIES
        | CONSTRUCTOR_PRIOR_DEPENDENCIES
        | {
            "gamma_tenure",
            "tau_hist_race",
        }
    ),
}

EXPECTED_LATENT_DEPENDENCIES = {
    "like_pace_contrast": {"alpha_dy"},
    "like_pace_level": {"alpha_dy", "car_csy"},
    "like_q_contrast": {"alpha_dy"},
    "like_q_level": {"alpha_dy", "car_csy"},
    "like_hist_quali": {"alpha_dy", "car_csy"},
    "like_hist_race": {"alpha_dy", "car_csy"},
}


def variable_names(variables):
    return tuple(variable.name for variable in variables)


def model_registration_signature(model):
    return (
        tuple(model.named_vars),
        variable_names(model.free_RVs),
        variable_names(model.deterministics),
        variable_names(model.observed_RVs),
        variable_names(model.potentials),
        variable_names(model.value_vars),
    )


def graph_dependencies(variable, candidates):
    from pytensor.graph.traversal import ancestors

    graph = set(ancestors([variable]))

    # A free RV is not considered a dependency of itself.
    graph.discard(variable)

    return {
        candidate.name
        for candidate in candidates
        if candidate in graph
    }


@pytest.fixture(scope="module")
def frozen_model(frozen_inputs):
    import pymc as pm

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None

    before = deepcopy(frozen_inputs)

    model = frozen_inputs.build()

    assert isinstance(model, pm.Model)

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None

    assert_inputs_unchanged(
        frozen_inputs,
        before,
    )

    registration_before = (
        model_registration_signature(model)
    )

    yield model

    assert (
        model_registration_signature(model)
        == registration_before
    )

    assert_inputs_unchanged(
        frozen_inputs,
        before,
    )

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None


def test_frozen_model_type(frozen_model):
    import pymc as pm

    assert isinstance(frozen_model, pm.Model)


def test_frozen_model_named_variable_order(frozen_model):
    assert tuple(frozen_model.named_vars) == (
        EXPECTED_NAMED_VARS
    )

    assert len(frozen_model.named_vars) == 21


@pytest.mark.parametrize(
    "attribute, expected",
    [
        ("free_RVs", EXPECTED_FREE_RVS),
        ("deterministics", EXPECTED_DETERMINISTICS),
        ("observed_RVs", EXPECTED_OBSERVED_RVS),
        ("potentials", EXPECTED_POTENTIALS),
    ],
)
def test_frozen_model_variable_categories(
    frozen_model,
    attribute,
    expected,
):
    variables = getattr(frozen_model, attribute)

    assert variable_names(variables) == expected

    for variable in variables:
        assert (
            frozen_model.named_vars[variable.name]
            is variable
        )


def test_frozen_model_category_partition(frozen_model):
    categories = (
        frozen_model.free_RVs,
        frozen_model.deterministics,
        frozen_model.observed_RVs,
        frozen_model.potentials,
    )

    registered = [
        variable
        for category in categories
        for variable in category
    ]

    assert len(registered) == 21
    assert len(set(registered)) == 21

    assert set(registered) == set(
        frozen_model.named_vars.values()
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_NAMED_VARS,
)
def test_frozen_model_variable_dtype(
    frozen_model,
    name,
):
    assert (
        frozen_model.named_vars[name].dtype
        == "float64"
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_NAMED_VARS,
)
def test_frozen_model_variable_rank(
    frozen_model,
    name,
):
    vector_names = (
        set(EXPECTED_VECTOR_LENGTHS)
        | set(EXPECTED_DETERMINISTICS)
    )

    expected_rank = int(name in vector_names)

    assert (
        frozen_model.named_vars[name].ndim
        == expected_rank
    )


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_VECTOR_LENGTHS),
)
def test_frozen_model_static_vector_lengths(
    frozen_model,
    name,
):
    variable = frozen_model.named_vars[name]

    assert variable.type.shape == (
        EXPECTED_VECTOR_LENGTHS[name],
    )


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_DISTRIBUTIONS),
)
def test_frozen_model_distribution_identity(
    frozen_model,
    name,
):
    import pymc as pm

    variable = frozen_model.named_vars[name]

    distribution = getattr(
        pm,
        EXPECTED_DISTRIBUTIONS[name],
    )

    expected_op_type = type(
        distribution.rv_op
    )

    assert variable.owner is not None

    assert type(variable.owner.op) is (
        expected_op_type
    )


def test_frozen_model_value_variable_order(frozen_model):
    assert variable_names(
        frozen_model.value_vars
    ) == tuple(EXPECTED_VALUE_SHAPES)

    assert len(frozen_model.value_vars) == 13


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_VALUE_SHAPES),
)
def test_frozen_model_value_variable_shape(
    frozen_model,
    name,
):
    variables = {
        variable.name: variable
        for variable in frozen_model.value_vars
    }

    variable = variables[name]

    assert variable.type.shape == (
        EXPECTED_VALUE_SHAPES[name]
    )

    assert variable.dtype == "float64"


def test_frozen_model_free_scalar_dimensions(frozen_model):
    dimensions = 0

    for variable in frozen_model.value_vars:
        shape = variable.type.shape

        assert all(
            dimension is not None
            for dimension in shape
        )

        dimensions += int(
            np.prod(shape, dtype=np.int64)
        )

    assert dimensions == 1809


@pytest.mark.parametrize(
    "name",
    EXPECTED_FREE_RVS,
)
def test_frozen_model_value_variable_mapping(
    frozen_model,
    name,
):
    rv = frozen_model.named_vars[name]

    value = frozen_model.rvs_to_values[rv]

    if name in UNTRANSFORMED_RVS:
        expected_name = name
    else:
        expected_name = f"{name}_log__"

    assert value.name == expected_name

    assert any(
        value is candidate
        for candidate in frozen_model.value_vars
    )

    assert frozen_model.values_to_rvs[value] is rv


@pytest.mark.parametrize(
    "name",
    EXPECTED_FREE_RVS,
)
def test_frozen_model_transform_identity(
    frozen_model,
    name,
):
    from pymc.logprob.transforms import LogTransform

    rv = frozen_model.named_vars[name]

    transform = frozen_model.rvs_to_transforms[rv]

    if name in UNTRANSFORMED_RVS:
        assert transform is None
    else:
        assert type(transform) is LogTransform


def test_frozen_model_transform_counts(frozen_model):
    from pymc.logprob.transforms import LogTransform

    transforms = [
        frozen_model.rvs_to_transforms[rv]
        for rv in frozen_model.free_RVs
    ]

    assert sum(
        transform is None
        for transform in transforms
    ) == 3

    assert sum(
        type(transform) is LogTransform
        for transform in transforms
    ) == 10


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_OBSERVED_TABLES),
)
def test_frozen_model_observed_values(
    frozen_model,
    reference_features,
    name,
):
    rv = frozen_model.named_vars[name]

    value = frozen_model.rvs_to_values[rv]

    expected = reference_features[
        EXPECTED_OBSERVED_TABLES[name]
    ]["y"].to_numpy(dtype=np.float64)

    actual = value.data

    assert actual.dtype == np.float64

    assert actual.shape == (
        EXPECTED_VECTOR_LENGTHS[name],
    )

    assert np.isfinite(actual).all()

    np.testing.assert_array_equal(
        actual,
        expected,
        strict=True,
    )


def test_frozen_model_total_observed_values(frozen_model):
    count = sum(
        frozen_model.rvs_to_values[rv].data.size
        for rv in frozen_model.observed_RVs
    )

    assert count == 25102


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_FREE_DEPENDENCIES),
)
def test_frozen_model_free_dependencies(
    frozen_model,
    name,
):
    variable = frozen_model.named_vars[name]

    actual = graph_dependencies(
        variable,
        frozen_model.free_RVs,
    )

    assert actual == (
        EXPECTED_FREE_DEPENDENCIES[name]
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_FREE_RVS,
)
def test_frozen_model_free_prior_independence(
    frozen_model,
    name,
):
    variable = frozen_model.named_vars[name]

    assert graph_dependencies(
        variable,
        frozen_model.free_RVs,
    ) == set()


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_LATENT_DEPENDENCIES),
)
def test_frozen_model_registered_latent_dependencies(
    frozen_model,
    name,
):
    variable = frozen_model.named_vars[name]

    actual = graph_dependencies(
        variable,
        frozen_model.deterministics,
    )

    assert actual == (
        EXPECTED_LATENT_DEPENDENCIES[name]
    )


def test_frozen_model_context_restored(frozen_model):
    import pymc as pm

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None



# ---------------------------------------------------------------------
# Frozen deterministic latent-state numerical regression
# ---------------------------------------------------------------------

EXPECTED_LATENT_SHAPES = {
    "alpha_dy": (1244,),
    "car_csy": (555,),
}

LATENT_INPUT_NAMES = (
    "theta_z",
    "drift_z",
    "car_z",
    "sigma_driver_base",
    "sigma_driver_drift",
    "sigma_car",
)


@pytest.fixture(scope="module")
def fixed_latent_inputs():
    """Nonzero constrained inputs used in the accepted G.4b gate."""

    result = {
        "theta_z": np.linspace(
            -0.5,
            0.5,
            259,
            dtype=np.float64,
        ),
        "drift_z": np.linspace(
            -0.25,
            0.25,
            985,
            dtype=np.float64,
        ),
        "car_z": np.linspace(
            -0.4,
            0.4,
            555,
            dtype=np.float64,
        ),
        "sigma_driver_base": np.array(
            0.6,
            dtype=np.float64,
        ),
        "sigma_driver_drift": np.array(
            0.2,
            dtype=np.float64,
        ),
        "sigma_car": np.array(
            0.7,
            dtype=np.float64,
        ),
    }

    before = {
        name: value.copy()
        for name, value in result.items()
    }

    yield result

    assert tuple(result) == LATENT_INPUT_NAMES

    for name, expected in before.items():
        np.testing.assert_array_equal(
            result[name],
            expected,
            strict=True,
        )


@pytest.fixture(scope="module")
def reference_latent_states(
    frozen_inputs,
    fixed_latent_inputs,
):
    """Independent NumPy/SciPy reconstruction of both latent states."""

    index = frozen_inputs.index
    operators = frozen_inputs.operators

    theta = fixed_latent_inputs["theta_z"]
    drift = fixed_latent_inputs["drift_z"]
    car = fixed_latent_inputs["car_z"]

    sigma_base = fixed_latent_inputs["sigma_driver_base"]
    sigma_drift = fixed_latent_inputs["sigma_driver_drift"]
    sigma_car = fixed_latent_inputs["sigma_car"]

    driver_base = (
        sigma_base * theta[index.dy_to_driver]
    )

    driver_drift = (
        sigma_drift * (operators.L_driver @ drift)
    )

    alpha_expected = (
        operators.P_driver
        @ (driver_base + driver_drift)
    )

    car_expected = (
        operators.P_car @ (sigma_car * car)
    )

    return {
        "alpha_dy": alpha_expected,
        "car_csy": car_expected,
    }


@pytest.fixture(scope="module")
def substituted_latent_graphs(
    frozen_model,
    fixed_latent_inputs,
):
    """Replace stochastic inputs in the registered deterministics."""

    import pytensor.tensor as pt
    from pytensor.graph.replace import clone_replace

    replacements = {
        frozen_model.named_vars[name]: pt.constant(
            value.copy()
        )
        for name, value in fixed_latent_inputs.items()
    }

    original_graphs = [
        frozen_model.named_vars[name]
        for name in EXPECTED_LATENT_SHAPES
    ]

    graphs = clone_replace(
        original_graphs,
        replace=replacements,
    )

    assert len(graphs) == 2

    return dict(
        zip(EXPECTED_LATENT_SHAPES, graphs)
    )


@pytest.fixture(scope="module")
def compiled_latent_function(
    substituted_latent_graphs,
    frozen_model,
):
    """Compile only the two deterministic, stochastic-free graphs."""

    import pytensor

    from pytensor.graph.traversal import ancestors
    from pytensor.tensor.random.op import RandomVariable

    outputs = [
        substituted_latent_graphs[name]
        for name in EXPECTED_LATENT_SHAPES
    ]

    graph = set(ancestors(outputs))

    assert not graph.intersection(
        frozen_model.free_RVs
    )

    assert not any(
        variable.owner is not None
        and isinstance(
            variable.owner.op,
            RandomVariable,
        )
        for variable in graph
    )

    return pytensor.function(
        [],
        outputs,
        mode="FAST_COMPILE",
    )


@pytest.fixture(scope="module")
def evaluated_latent_states(
    compiled_latent_function,
):
    first = compiled_latent_function()

    assert len(first) == 2

    # Snapshot the first evaluation before executing the function again.
    first = {
        name: np.array(value, copy=True)
        for name, value in zip(
            EXPECTED_LATENT_SHAPES,
            first,
        )
    }

    second = compiled_latent_function()

    assert len(second) == 2

    second = {
        name: np.array(value, copy=True)
        for name, value in zip(
            EXPECTED_LATENT_SHAPES,
            second,
        )
    }

    return first, second


def test_frozen_fixed_latent_input_inventory(
    fixed_latent_inputs,
):
    assert tuple(fixed_latent_inputs) == (
        LATENT_INPUT_NAMES
    )

    assert len(fixed_latent_inputs) == 6


@pytest.mark.parametrize(
    "name",
    LATENT_INPUT_NAMES,
)
def test_frozen_fixed_latent_input_contract(
    name,
    fixed_latent_inputs,
):
    value = fixed_latent_inputs[name]

    assert isinstance(value, np.ndarray)
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

    expected_shapes = {
        "theta_z": (259,),
        "drift_z": (985,),
        "car_z": (555,),
        "sigma_driver_base": (),
        "sigma_driver_drift": (),
        "sigma_car": (),
    }

    assert value.shape == expected_shapes[name]

    if name.startswith("sigma_"):
        assert value.item() > 0.0
    else:
        assert np.any(value != 0.0)
        assert np.any(value < 0.0)
        assert np.any(value > 0.0)


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_LATENT_SHAPES),
)
def test_frozen_latent_graph_substitution(
    name,
    substituted_latent_graphs,
    frozen_model,
):
    from pytensor.graph.traversal import ancestors
    from pytensor.tensor.random.op import RandomVariable

    variable = substituted_latent_graphs[name]

    assert variable is not frozen_model.named_vars[name]
    assert variable.dtype == "float64"
    assert variable.ndim == 1

    graph = set(ancestors([variable]))

    assert not graph.intersection(
        frozen_model.free_RVs
    )

    assert not graph.intersection(
        frozen_model.observed_RVs
    )

    random_operations = [
        node.owner.op
        for node in graph
        if node.owner is not None
        and isinstance(
            node.owner.op,
            RandomVariable,
        )
    ]

    assert not random_operations


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_LATENT_SHAPES),
)
def test_frozen_reference_latent_state_contract(
    name,
    reference_latent_states,
):
    value = reference_latent_states[name]

    assert isinstance(value, np.ndarray)
    assert value.shape == EXPECTED_LATENT_SHAPES[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

    assert np.any(value != 0.0)


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_LATENT_SHAPES),
)
def test_frozen_evaluated_latent_state_contract(
    name,
    evaluated_latent_states,
):
    for evaluation in evaluated_latent_states:

        value = evaluation[name]

        assert isinstance(value, np.ndarray)
        assert value.shape == EXPECTED_LATENT_SHAPES[name]
        assert value.dtype == np.float64
        assert np.isfinite(value).all()

        assert np.any(value != 0.0)


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_LATENT_SHAPES),
)
def test_frozen_latent_state_numerical_equivalence(
    name,
    evaluated_latent_states,
    reference_latent_states,
):
    expected = reference_latent_states[name]

    for evaluation_number, evaluation in enumerate(
        evaluated_latent_states,
        start=1,
    ):

        actual = evaluation[name]

        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert np.isfinite(actual).all()
        assert np.isfinite(expected).all()

        max_error = float(
            np.max(np.abs(actual - expected))
        )

        print(
            f"{name}: "
            f"evaluation={evaluation_number}, "
            f"comparisons={actual.size}, "
            f"max_abs_error={max_error:.12e}, "
            f"atol={LATENT_ATOL:.1e}, "
            f"rtol={RTOL:.1e}"
        )

        np.testing.assert_allclose(
            actual,
            expected,
            atol=LATENT_ATOL,
            rtol=RTOL,
            equal_nan=False,
        )


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_LATENT_SHAPES),
)
def test_frozen_latent_state_repeatability(
    name,
    evaluated_latent_states,
):
    first, second = evaluated_latent_states

    np.testing.assert_array_equal(
        first[name],
        second[name],
        strict=True,
    )

    assert first[name] is not second[name]

    assert not np.shares_memory(
        first[name],
        second[name],
    )


def test_frozen_total_latent_dimensions(
    evaluated_latent_states,
    reference_latent_states,
):
    for evaluation in evaluated_latent_states:

        assert sum(
            value.size
            for value in evaluation.values()
        ) == 1799

    assert sum(
        value.size
        for value in reference_latent_states.values()
    ) == 1799


def test_frozen_latent_evaluation_preserves_registration(
    frozen_model,
    evaluated_latent_states,
):
    import pymc as pm

    assert model_registration_signature(
        frozen_model
    ) == (
        EXPECTED_NAMED_VARS,
        EXPECTED_FREE_RVS,
        EXPECTED_DETERMINISTICS,
        EXPECTED_OBSERVED_RVS,
        EXPECTED_POTENTIALS,
        tuple(EXPECTED_VALUE_SHAPES),
    )

    for name in EXPECTED_LATENT_SHAPES:

        variable = frozen_model.named_vars[name]

        assert graph_dependencies(
            variable,
            frozen_model.free_RVs,
        ) == EXPECTED_FREE_DEPENDENCIES[name]

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None



# ---------------------------------------------------------------------
# Frozen unconstrained initial-point regression
# ---------------------------------------------------------------------

INITIAL_EVALUATION_NAMES = (
    "a_first",
    "a_repeat",
    "a_other_seed",
    "b_first",
    "b_other_seed",
)

INITIAL_COMPARISON_PAIRS = (
    ("a_first", "a_repeat"),
    ("a_first", "a_other_seed"),
    ("a_first", "b_first"),
    ("a_first", "b_other_seed"),
    ("a_other_seed", "b_other_seed"),
    ("b_first", "b_other_seed"),
)


@pytest.fixture(scope="module")
def frozen_initial_reference():
    """Load the original notebook initial point without coercion."""

    from pantheon.config import ProjectPaths

    paths = ProjectPaths.discover()

    path = (
        paths.benchmarks_dir
        / "v2.2-live-r21"
        / "deterministic_inputs"
        / "log_probability"
        / "initial.npz"
    )

    with np.load(
        path,
        allow_pickle=False,
    ) as archive:

        assert tuple(archive.files) == tuple(
            EXPECTED_VALUE_SHAPES
        )

        point = {
            name: archive[name].copy()
            for name in archive.files
        }

    before = {
        name: value.copy()
        for name, value in point.items()
    }

    yield point

    assert tuple(point) == tuple(before)

    for name in before:

        np.testing.assert_array_equal(
            point[name],
            before[name],
            strict=True,
        )


@pytest.fixture(scope="module")
def independent_frozen_model(
    frozen_inputs,
    frozen_model,
):
    """Construct a second model from the same frozen inputs."""

    import pymc as pm

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None

    model = frozen_inputs.build()

    assert model is not frozen_model

    signature = model_registration_signature(
        model
    )

    assert signature == model_registration_signature(
        frozen_model
    )

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None

    yield model

    assert model_registration_signature(
        model
    ) == signature

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None


@pytest.fixture(scope="module")
def evaluated_initial_points(
    frozen_model,
    independent_frozen_model,
):
    """Retain the actual returned dictionaries and arrays."""

    import pymc as pm

    evaluations = (
        ("a_first", frozen_model, 12345),
        ("a_repeat", frozen_model, 12345),
        ("a_other_seed", frozen_model, 67890),
        ("b_first", independent_frozen_model, 12345),
        ("b_other_seed", independent_frozen_model, 67890),
    )

    points = {}
    snapshots = {}

    for name, model, seed in evaluations:

        assert pm.Model.get_context(
            error_if_none=False,
        ) is None

        point = model.initial_point(
            random_seed=seed,
        )

        assert isinstance(point, dict)

        assert tuple(point) == tuple(
            EXPECTED_VALUE_SHAPES
        )

        # Keep the original returned arrays for storage checks.
        points[name] = point

        snapshots[name] = {
            key: value.copy()
            for key, value in point.items()
        }

        assert pm.Model.get_context(
            error_if_none=False,
        ) is None

    # Later initializations must not modify earlier results.
    for name, point in points.items():

        for key, expected in snapshots[name].items():

            np.testing.assert_array_equal(
                point[key],
                expected,
                strict=True,
            )

    yield points

    assert tuple(points) == INITIAL_EVALUATION_NAMES

    for name, point in points.items():

        assert tuple(point) == tuple(
            EXPECTED_VALUE_SHAPES
        )

        for key, expected in snapshots[name].items():

            np.testing.assert_array_equal(
                point[key],
                expected,
                strict=True,
            )


def test_frozen_initial_reference_inventory(
    frozen_initial_reference,
):
    assert tuple(frozen_initial_reference) == tuple(
        EXPECTED_VALUE_SHAPES
    )

    assert len(frozen_initial_reference) == 13

    assert sum(
        value.size
        for value in frozen_initial_reference.values()
    ) == 1809


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_VALUE_SHAPES),
)
def test_frozen_initial_reference_contract(
    name,
    frozen_initial_reference,
):
    value = frozen_initial_reference[name]

    assert isinstance(value, np.ndarray)
    assert value.shape == EXPECTED_VALUE_SHAPES[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()


def test_frozen_independent_model_registration(
    frozen_model,
    independent_frozen_model,
):
    assert frozen_model is not independent_frozen_model

    assert model_registration_signature(
        frozen_model
    ) == model_registration_signature(
        independent_frozen_model
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_NAMED_VARS,
)
def test_frozen_independent_named_variables(
    name,
    frozen_model,
    independent_frozen_model,
):
    first = frozen_model.named_vars[name]
    second = independent_frozen_model.named_vars[name]

    assert first is not second
    assert first.name == second.name
    assert first.dtype == second.dtype
    assert first.ndim == second.ndim


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_VALUE_SHAPES),
)
def test_frozen_independent_value_variables(
    name,
    frozen_model,
    independent_frozen_model,
):
    first = {
        variable.name: variable
        for variable in frozen_model.value_vars
    }

    second = {
        variable.name: variable
        for variable in independent_frozen_model.value_vars
    }

    assert first[name] is not second[name]
    assert first[name].dtype == second[name].dtype
    assert first[name].ndim == second[name].ndim


def test_frozen_initial_evaluation_inventory(
    evaluated_initial_points,
):
    assert tuple(
        evaluated_initial_points
    ) == INITIAL_EVALUATION_NAMES

    assert len(evaluated_initial_points) == 5


@pytest.mark.parametrize(
    "evaluation",
    INITIAL_EVALUATION_NAMES,
)
def test_frozen_initial_point_inventory(
    evaluation,
    evaluated_initial_points,
):
    point = evaluated_initial_points[evaluation]

    assert isinstance(point, dict)

    assert tuple(point) == tuple(
        EXPECTED_VALUE_SHAPES
    )

    assert len(point) == 13

    assert sum(
        value.size
        for value in point.values()
    ) == 1809


@pytest.mark.parametrize(
    "evaluation",
    INITIAL_EVALUATION_NAMES,
)
@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_VALUE_SHAPES),
)
def test_frozen_initial_point_exact_equivalence(
    name,
    evaluation,
    evaluated_initial_points,
    frozen_initial_reference,
):
    actual = evaluated_initial_points[evaluation][name]
    expected = frozen_initial_reference[name]

    assert isinstance(actual, np.ndarray)
    assert actual.shape == EXPECTED_VALUE_SHAPES[name]
    assert actual.dtype == np.float64
    assert np.isfinite(actual).all()

    np.testing.assert_array_equal(
        actual,
        expected,
        strict=True,
    )


@pytest.mark.parametrize(
    "evaluation",
    INITIAL_EVALUATION_NAMES,
)
def test_frozen_initial_point_numerical_summary(
    evaluation,
    evaluated_initial_points,
    frozen_initial_reference,
):
    point = evaluated_initial_points[evaluation]

    comparisons = 0
    max_error = 0.0

    for name, actual in point.items():

        expected = frozen_initial_reference[name]

        comparisons += actual.size

        error = float(
            np.max(
                np.abs(actual - expected)
            )
        )

        max_error = max(max_error, error)

    print(
        f"{evaluation}: "
        f"comparisons={comparisons}, "
        f"max_abs_error={max_error:.12e}"
    )

    assert comparisons == 1809
    assert max_error == 0.0


@pytest.mark.parametrize(
    "first_name,second_name",
    INITIAL_COMPARISON_PAIRS,
)
@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_VALUE_SHAPES),
)
def test_frozen_initial_point_repeatability(
    name,
    first_name,
    second_name,
    evaluated_initial_points,
):
    first = evaluated_initial_points[first_name][name]
    second = evaluated_initial_points[second_name][name]

    np.testing.assert_array_equal(
        first,
        second,
        strict=True,
    )


def test_frozen_initial_point_dictionary_independence(
    evaluated_initial_points,
    frozen_initial_reference,
):
    from itertools import combinations

    points = [
        frozen_initial_reference,
        *evaluated_initial_points.values(),
    ]

    for first, second in combinations(points, 2):

        assert first is not second


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_VALUE_SHAPES),
)
def test_frozen_initial_point_storage_independence(
    name,
    evaluated_initial_points,
    frozen_initial_reference,
):
    from itertools import combinations

    arrays = [
        frozen_initial_reference[name],
        *(
            point[name]
            for point in evaluated_initial_points.values()
        ),
    ]

    for first, second in combinations(arrays, 2):

        assert first is not second

        assert not np.shares_memory(
            first,
            second,
        )


def test_frozen_initialization_preserves_registration(
    frozen_model,
    independent_frozen_model,
    evaluated_initial_points,
):
    import pymc as pm

    expected = (
        EXPECTED_NAMED_VARS,
        EXPECTED_FREE_RVS,
        EXPECTED_DETERMINISTICS,
        EXPECTED_OBSERVED_RVS,
        EXPECTED_POTENTIALS,
        tuple(EXPECTED_VALUE_SHAPES),
    )

    for model in (
        frozen_model,
        independent_frozen_model,
    ):

        assert model_registration_signature(
            model
        ) == expected

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None



# ---------------------------------------------------------------------
# Frozen joint and component log-probability regression
# ---------------------------------------------------------------------


LOGP_POINT_NAMES = (
    "initial",
    "latent_perturbation",
    "global_perturbation",
    "joint_perturbation",
    "larger_joint_perturbation",
)

LOGP_COMPONENT_NAMES = (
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
    "like_pace_contrast",
    "like_pace_level",
    "like_q_contrast",
    "like_q_level",
    "like_hist_quali",
    "like_hist_race",
)

LOGP_COMPONENT_SHAPES = {
    "sigma_driver_base": (),
    "theta_z": (259,),
    "sigma_driver_drift": (),
    "drift_z": (985,),
    "sigma_car": (),
    "car_z": (555,),
    "gamma_tenure": (),
    "sigma_pace_contrast": (),
    "sigma_pace_level": (),
    "sigma_q_contrast": (),
    "sigma_q_level": (),
    "tau_hist_quali": (),
    "tau_hist_race": (),
    "like_pace_contrast": (5258,),
    "like_pace_level": (5258,),
    "like_q_contrast": (9427,),
    "like_q_level": (5159,),
    "like_hist_quali": (),
    "like_hist_race": (),
}

LOGP_CHANGED_COORDINATES = {
    "initial": 0,
    "latent_perturbation": 1799,
    "global_perturbation": 10,
    "joint_perturbation": 1809,
    "larger_joint_perturbation": 1809,
}


@pytest.fixture(scope="module")
def frozen_logp_directory():

    from pantheon.config import ProjectPaths

    paths = ProjectPaths.discover()

    return (
        paths.benchmarks_dir
        / "v2.2-live-r21"
        / "deterministic_inputs"
        / "log_probability"
    )


@pytest.fixture(scope="module")
def frozen_logp_reference(frozen_logp_directory):

    reference = pd.read_csv(
        frozen_logp_directory
        / "expected_log_probability.csv",
        float_precision="round_trip",
    )

    assert tuple(reference.columns) == (
        "point",
        "total_logp",
        *LOGP_COMPONENT_NAMES,
    )

    assert tuple(reference["point"]) == LOGP_POINT_NAMES

    reference = reference.set_index(
        "point",
        verify_integrity=True,
    )

    before = reference.copy(deep=True)

    yield reference

    pd.testing.assert_frame_equal(
        reference,
        before,
        check_exact=True,
    )


@pytest.fixture(scope="module")
def frozen_logp_points(frozen_logp_directory):

    points = {}

    for point_name in LOGP_POINT_NAMES:

        path = (
            frozen_logp_directory
            / f"{point_name}.npz"
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as archive:

            assert tuple(archive.files) == tuple(
                EXPECTED_VALUE_SHAPES
            )

            points[point_name] = {
                name: archive[name].copy()
                for name in archive.files
            }

    before = deepcopy(points)

    yield points

    assert tuple(points) == tuple(before)

    for point_name, point in points.items():

        assert tuple(point) == tuple(
            before[point_name]
        )

        for name, value in point.items():

            np.testing.assert_array_equal(
                value,
                before[point_name][name],
                strict=True,
            )


@pytest.fixture(scope="module")
def compiled_frozen_logp(
    frozen_model,
    independent_frozen_model,
):

    import pymc as pm

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None

    models = (
        frozen_model,
        independent_frozen_model,
    )

    before = tuple(
        model_registration_signature(model)
        for model in models
    )

    components = [
        frozen_model.named_vars[name]
        for name in LOGP_COMPONENT_NAMES
    ]

    primary = frozen_model.compile_logp(
        jacobian=True,
        sum=True,
    )

    unsummed = frozen_model.compile_logp(
        vars=components,
        jacobian=True,
        sum=False,
    )

    independent = independent_frozen_model.compile_logp(
        jacobian=True,
        sum=True,
    )

    assert all(
        callable(function)
        for function in (
            primary,
            unsummed,
            independent,
        )
    )

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None

    yield primary, unsummed, independent

    assert tuple(
        model_registration_signature(model)
        for model in models
    ) == before

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None


def evaluate_joint_logp(function, point):

    value = np.asarray(
        function(point)
    )

    assert value.shape == ()
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

    return value.copy()


def evaluate_component_logp(function, point):

    values = function(point)

    assert isinstance(values, (list, tuple))
    assert len(values) == 19

    result = {}

    for name, value in zip(
        LOGP_COMPONENT_NAMES,
        values,
    ):

        array = np.asarray(value)

        assert array.shape == LOGP_COMPONENT_SHAPES[name]
        assert array.dtype == np.float64
        assert np.isfinite(array).all()

        result[name] = array.copy()

    return result


@pytest.fixture(scope="module")
def evaluated_frozen_logp(
    frozen_inputs,
    frozen_model,
    independent_frozen_model,
    frozen_logp_points,
    compiled_frozen_logp,
):

    import pymc as pm

    before_inputs = deepcopy(frozen_inputs)
    before_points = deepcopy(frozen_logp_points)

    models = (
        frozen_model,
        independent_frozen_model,
    )

    before_registration = tuple(
        model_registration_signature(model)
        for model in models
    )

    primary, unsummed, independent = (
        compiled_frozen_logp
    )

    evaluations = {}

    for point_name in LOGP_POINT_NAMES:

        point = frozen_logp_points[point_name]

        assert pm.Model.get_context(
            error_if_none=False,
        ) is None

        joint_first = evaluate_joint_logp(
            primary,
            point,
        )

        components_first = evaluate_component_logp(
            unsummed,
            point,
        )

        joint_repeat = evaluate_joint_logp(
            primary,
            point,
        )

        components_repeat = evaluate_component_logp(
            unsummed,
            point,
        )

        joint_independent = evaluate_joint_logp(
            independent,
            point,
        )

        evaluations[point_name] = {
            "joint_first": joint_first,
            "joint_repeat": joint_repeat,
            "joint_independent": joint_independent,
            "components_first": components_first,
            "components_repeat": components_repeat,
        }

        assert pm.Model.get_context(
            error_if_none=False,
        ) is None

    def assert_preserved():

        assert_inputs_unchanged(
            frozen_inputs,
            before_inputs,
        )

        assert tuple(
            model_registration_signature(model)
            for model in models
        ) == before_registration

        for point_name, point in frozen_logp_points.items():

            assert tuple(point) == tuple(
                before_points[point_name]
            )

            for name, value in point.items():

                np.testing.assert_array_equal(
                    value,
                    before_points[point_name][name],
                    strict=True,
                )

        assert pm.Model.get_context(
            error_if_none=False,
        ) is None

    assert_preserved()

    yield evaluations

    assert_preserved()


def test_frozen_logp_reference_inventory(
    frozen_logp_reference,
):

    assert tuple(
        frozen_logp_reference.index
    ) == LOGP_POINT_NAMES

    assert tuple(
        frozen_logp_reference.columns
    ) == (
        "total_logp",
        *LOGP_COMPONENT_NAMES,
    )

    assert frozen_logp_reference.shape == (5, 20)

    assert all(
        dtype == np.float64
        for dtype in frozen_logp_reference.dtypes
    )

    assert np.isfinite(
        frozen_logp_reference.to_numpy()
    ).all()


def test_frozen_logp_component_inventory(
    frozen_model,
):

    actual = tuple(
        variable.name
        for variable in (
            *frozen_model.free_RVs,
            *frozen_model.observed_RVs,
            *frozen_model.potentials,
        )
    )

    assert actual == LOGP_COMPONENT_NAMES

    assert len(actual) == 19

    assert tuple(
        LOGP_COMPONENT_SHAPES
    ) == LOGP_COMPONENT_NAMES

    assert len(frozen_model.free_RVs) == 13
    assert len(frozen_model.observed_RVs) == 4
    assert len(frozen_model.potentials) == 2


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_logp_point_inventory(
    point_name,
    frozen_logp_points,
):

    point = frozen_logp_points[point_name]

    assert tuple(point) == tuple(
        EXPECTED_VALUE_SHAPES
    )

    assert len(point) == 13

    assert sum(
        value.size
        for value in point.values()
    ) == 1809


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_VALUE_SHAPES),
)
def test_frozen_logp_point_array_contract(
    name,
    point_name,
    frozen_logp_points,
):

    value = frozen_logp_points[point_name][name]

    assert isinstance(value, np.ndarray)
    assert value.shape == EXPECTED_VALUE_SHAPES[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_logp_perturbation_contract(
    point_name,
    frozen_logp_points,
):

    initial = frozen_logp_points["initial"]
    point = frozen_logp_points[point_name]

    changed = sum(
        int(
            np.count_nonzero(
                point[name] != initial[name]
            )
        )
        for name in EXPECTED_VALUE_SHAPES
    )

    assert changed == LOGP_CHANGED_COORDINATES[
        point_name
    ]


def test_frozen_logp_initial_point_consistency(
    frozen_logp_points,
    frozen_initial_reference,
):

    initial = frozen_logp_points["initial"]

    for name in EXPECTED_VALUE_SHAPES:

        np.testing.assert_array_equal(
            initial[name],
            frozen_initial_reference[name],
            strict=True,
        )


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_joint_logp_output_contract(
    point_name,
    evaluated_frozen_logp,
):

    result = evaluated_frozen_logp[point_name]

    for key in (
        "joint_first",
        "joint_repeat",
        "joint_independent",
    ):

        value = result[key]

        assert isinstance(value, np.ndarray)
        assert value.shape == ()
        assert value.dtype == np.float64
        assert np.isfinite(value).all()


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
@pytest.mark.parametrize(
    "name",
    LOGP_COMPONENT_NAMES,
)
def test_frozen_component_logp_output_contract(
    name,
    point_name,
    evaluated_frozen_logp,
):

    result = evaluated_frozen_logp[point_name]

    for key in (
        "components_first",
        "components_repeat",
    ):

        components = result[key]

        assert tuple(
            components
        ) == LOGP_COMPONENT_NAMES

        value = components[name]

        assert isinstance(value, np.ndarray)
        assert value.shape == LOGP_COMPONENT_SHAPES[name]
        assert value.dtype == np.float64
        assert np.isfinite(value).all()


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_joint_logp_equivalence(
    point_name,
    evaluated_frozen_logp,
    frozen_logp_reference,
):

    actual = evaluated_frozen_logp[
        point_name
    ]["joint_first"]

    expected = frozen_logp_reference.loc[
        point_name,
        "total_logp",
    ]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=LOGP_ATOL,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
@pytest.mark.parametrize(
    "name",
    LOGP_COMPONENT_NAMES,
)
def test_frozen_component_logp_equivalence(
    name,
    point_name,
    evaluated_frozen_logp,
    frozen_logp_reference,
):

    array = evaluated_frozen_logp[
        point_name
    ]["components_first"][name]

    actual = np.sum(
        array,
        dtype=np.float64,
    )

    expected = frozen_logp_reference.loc[
        point_name,
        name,
    ]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=LOGP_ATOL,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_joint_component_sum_consistency(
    point_name,
    evaluated_frozen_logp,
):

    import math

    result = evaluated_frozen_logp[point_name]

    component_total = math.fsum(
        float(
            np.sum(
                result["components_first"][name],
                dtype=np.float64,
            )
        )
        for name in LOGP_COMPONENT_NAMES
    )

    np.testing.assert_allclose(
        result["joint_first"],
        component_total,
        atol=LOGP_ATOL,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_joint_logp_repeatability(
    point_name,
    evaluated_frozen_logp,
):

    result = evaluated_frozen_logp[point_name]

    np.testing.assert_array_equal(
        result["joint_first"],
        result["joint_repeat"],
        strict=True,
    )


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
@pytest.mark.parametrize(
    "name",
    LOGP_COMPONENT_NAMES,
)
def test_frozen_component_logp_repeatability(
    name,
    point_name,
    evaluated_frozen_logp,
):

    result = evaluated_frozen_logp[point_name]

    first = result["components_first"][name]
    repeat = result["components_repeat"][name]

    np.testing.assert_array_equal(
        first,
        repeat,
        strict=True,
    )


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_independent_joint_logp_equivalence(
    point_name,
    evaluated_frozen_logp,
):

    result = evaluated_frozen_logp[point_name]

    np.testing.assert_array_equal(
        result["joint_first"],
        result["joint_independent"],
        strict=True,
    )


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_independent_joint_logp_reference(
    point_name,
    evaluated_frozen_logp,
    frozen_logp_reference,
):

    actual = evaluated_frozen_logp[
        point_name
    ]["joint_independent"]

    expected = frozen_logp_reference.loc[
        point_name,
        "total_logp",
    ]

    np.testing.assert_allclose(
        actual,
        expected,
        atol=LOGP_ATOL,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "point_name",
    LOGP_POINT_NAMES,
)
def test_frozen_logp_numerical_summary(
    point_name,
    evaluated_frozen_logp,
    frozen_logp_reference,
):

    import math

    result = evaluated_frozen_logp[point_name]

    expected = frozen_logp_reference.loc[
        point_name
    ]

    actual_joint = float(
        result["joint_first"]
    )

    expected_joint = float(
        expected["total_logp"]
    )

    component_sums = {
        name: float(
            np.sum(
                result["components_first"][name],
                dtype=np.float64,
            )
        )
        for name in LOGP_COMPONENT_NAMES
    }

    joint_error = abs(
        actual_joint - expected_joint
    )

    component_error = max(
        abs(
            component_sums[name]
            - float(expected[name])
        )
        for name in LOGP_COMPONENT_NAMES
    )

    sum_error = abs(
        actual_joint
        - math.fsum(component_sums.values())
    )

    repeat_error = abs(
        actual_joint
        - float(result["joint_repeat"])
    )

    independent_error = abs(
        actual_joint
        - float(result["joint_independent"])
    )

    print(
        f"{point_name}: "
        f"joint={actual_joint:.15f}, "
        f"joint_error={joint_error:.12e}, "
        f"component_max_error={component_error:.12e}, "
        f"sum_error={sum_error:.12e}, "
        f"repeat_error={repeat_error:.12e}, "
        f"independent_error={independent_error:.12e}"
    )

    assert joint_error <= LOGP_ATOL
    assert component_error <= LOGP_ATOL
    assert sum_error <= LOGP_ATOL
    assert repeat_error == 0.0
    assert independent_error == 0.0


def test_frozen_logp_preserves_model_registration(
    frozen_model,
    independent_frozen_model,
    evaluated_frozen_logp,
):

    import pymc as pm

    expected = (
        EXPECTED_NAMED_VARS,
        EXPECTED_FREE_RVS,
        EXPECTED_DETERMINISTICS,
        EXPECTED_OBSERVED_RVS,
        EXPECTED_POTENTIALS,
        tuple(EXPECTED_VALUE_SHAPES),
    )

    for model in (
        frozen_model,
        independent_frozen_model,
    ):

        assert model_registration_signature(
            model
        ) == expected

    assert pm.Model.get_context(
        error_if_none=False,
    ) is None
