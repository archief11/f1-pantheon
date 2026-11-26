"""Unit tests for the consolidated production feature builder."""

import inspect

from dataclasses import (
    fields,
    is_dataclass,
    FrozenInstanceError,
)

from unittest.mock import (
    Mock,
    patch,
    call,
)

import numpy as np
import pandas as pd
import pytest

from pantheon.config import Config
from pantheon.data.ergast import RawTables

from pantheon.features import builder

from pantheon.features.builder import (
    FEATURE_TABLE_NAMES,
    MODERN_OBSERVATION_NAMES,
    HISTORICAL_RANKING_NAMES,
    FeatureTables,
    FeatureBuildDiagnostics,
    build_features,
    build_features_with_diagnostics,
)

from pantheon.features.familiarity import (
    FamiliarityModel,
    FamiliarityLookup,
)


# ==========================================================
# Expected public contracts
# ==========================================================


EXPECTED_FEATURE_NAMES = (
    "driver_event_cov",
    "df_pace",
    "df_quali",
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
    "hist_quali",
    "hist_race",
)

EXPECTED_MODERN_NAMES = (
    "pace_contrast",
    "pace_level",
    "q_contrast",
    "q1_level",
)

EXPECTED_HISTORICAL_NAMES = (
    "hist_quali",
    "hist_race",
)

EXPECTED_DIAGNOSTIC_TYPES = {
    "base_pace": pd.DataFrame,
    "base_quali": pd.DataFrame,
    "familiarity": FamiliarityModel,
    "lookup": FamiliarityLookup,
}

SYNTHETIC_SHAPES = {
    "driver_event_cov": (10, 3),
    "df_pace": (20, 10),
    "df_quali": (30, 10),
    "pace_contrast": (8, 10),
    "pace_level": (8, 10),
    "q_contrast": (15, 11),
    "q1_level": (7, 11),
    "hist_quali": (12, 10),
    "hist_race": (9, 11),
}

SUMMARY_PROPERTIES = (
    "n_modern_observations",
    "n_historical_rankings",
    "n_likelihood_input_rows",
    "n_feature_rows",
    "n_feature_cells",
)


# ==========================================================
# Fixtures
# ==========================================================


@pytest.fixture(autouse=True)
def block_external_dependencies():

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError(
            "Unexpected network request."
        ),
    ), patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected pickle read."
        ),
    ), patch(
        "pandas.read_csv",
        side_effect=AssertionError(
            "Unexpected CSV read."
        ),
    ):

        yield


@pytest.fixture
def synthetic_tables():

    tables = {}

    for name, (n_rows, n_cols) in (
        SYNTHETIC_SHAPES.items()
    ):

        table = pd.DataFrame(
            np.arange(
                n_rows * n_cols,
                dtype=float,
            ).reshape(
                n_rows,
                n_cols,
            ),
            columns=[
                f"column_{i}"
                for i in range(n_cols)
            ],
        )

        if name == "q1_level":

            table.index = pd.Index(
                np.arange(n_rows) * 3,
                dtype="int64",
            )

        tables[name] = table

    return tables


@pytest.fixture
def features(synthetic_tables):

    return FeatureTables(
        **synthetic_tables
    )


@pytest.fixture
def raw():

    return RawTables(
        races=pd.DataFrame(),
        drivers=pd.DataFrame(),
        results=pd.DataFrame(),
        laps=pd.DataFrame(),
        qualifying=pd.DataFrame(),
        constructors=pd.DataFrame(),
        status=pd.DataFrame(),
        driver_ref={},
        driver_id={},
        constructor_ref={},
        status_map={},
    )


@pytest.fixture
def cfg():

    return Config(
        data_dir="unused",
        output_dir="unused",
    )


@pytest.fixture
def diagnostics(features):

    familiarity = FamiliarityModel(
        race_order=pd.DataFrame(),
        contexts=pd.DataFrame(),
        constructor_lookup=pd.DataFrame(),
        history={},
    )

    lookup = FamiliarityLookup(
        driver_event_cov=features.driver_event_cov,
        source_union=pd.DataFrame(),
        consistency=pd.DataFrame(),
    )

    return FeatureBuildDiagnostics(
        base_pace=pd.DataFrame(
            {"y_pace": [1.0, -1.0]}
        ),
        base_quali=pd.DataFrame(
            {"y_quali": [0.5, -0.5]}
        ),
        familiarity=familiarity,
        lookup=lookup,
    )


# ==========================================================
# Independent test helpers
# ==========================================================


def expected_counts(tables):

    modern_rows = sum(
        len(tables[name])
        for name in EXPECTED_MODERN_NAMES
    )

    historical_rows = sum(
        len(tables[name])
        for name in EXPECTED_HISTORICAL_NAMES
    )

    return {
        "n_modern_observations": modern_rows,
        "n_historical_rankings": historical_rows,
        "n_likelihood_input_rows": (
            modern_rows + historical_rows
        ),
        "n_feature_rows": sum(
            len(table)
            for table in tables.values()
        ),
        "n_feature_cells": sum(
            table.shape[0] * table.shape[1]
            for table in tables.values()
        ),
    }


def assert_exact(actual, expected):

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


def assert_argument(actual, expected):

    if isinstance(
        expected,
        (pd.DataFrame, RawTables, Config),
    ):

        assert actual is expected

    else:

        assert actual == expected


def assert_call_sequence(actual_calls, expected_calls):

    assert len(actual_calls) == len(
        expected_calls
    )

    for actual, expected in zip(
        actual_calls,
        expected_calls,
    ):

        actual_name, actual_args, actual_kwargs = actual

        expected_name, expected_args, expected_kwargs = expected

        assert actual_name == expected_name

        assert len(actual_args) == len(
            expected_args
        )

        for actual_arg, expected_arg in zip(
            actual_args,
            expected_args,
        ):

            assert_argument(
                actual_arg,
                expected_arg,
            )

        assert set(actual_kwargs) == set(
            expected_kwargs
        )

        for name in expected_kwargs:

            assert_argument(
                actual_kwargs[name],
                expected_kwargs[name],
            )


# ==========================================================
# 1. Public output contracts
# ==========================================================


@pytest.mark.parametrize(
    "contract",
    [
        FeatureTables,
        FeatureBuildDiagnostics,
    ],
)
def test_output_contract_is_dataclass(contract):

    assert is_dataclass(contract)


@pytest.mark.parametrize(
    "contract",
    [
        FeatureTables,
        FeatureBuildDiagnostics,
    ],
)
def test_output_contract_is_frozen(contract):

    assert contract.__dataclass_params__.frozen


@pytest.mark.parametrize(
    "contract",
    [
        FeatureTables,
        FeatureBuildDiagnostics,
    ],
)
def test_automatic_equality_disabled(contract):

    assert not contract.__dataclass_params__.eq


def test_feature_field_order():

    assert tuple(
        field.name
        for field in fields(FeatureTables)
    ) == EXPECTED_FEATURE_NAMES


def test_diagnostic_field_order():

    assert tuple(
        field.name
        for field in fields(FeatureBuildDiagnostics)
    ) == tuple(
        EXPECTED_DIAGNOSTIC_TYPES
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_FEATURE_NAMES,
)
def test_feature_field_type(name):

    field_types = {
        field.name: field.type
        for field in fields(FeatureTables)
    }

    assert field_types[name] is pd.DataFrame


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_DIAGNOSTIC_TYPES),
)
def test_diagnostic_field_type(name):

    field_types = {
        field.name: field.type
        for field in fields(FeatureBuildDiagnostics)
    }

    assert (
        field_types[name]
        is EXPECTED_DIAGNOSTIC_TYPES[name]
    )


def test_feature_name_constant():

    assert FEATURE_TABLE_NAMES == (
        EXPECTED_FEATURE_NAMES
    )


def test_modern_name_constant():

    assert MODERN_OBSERVATION_NAMES == (
        EXPECTED_MODERN_NAMES
    )


def test_historical_name_constant():

    assert HISTORICAL_RANKING_NAMES == (
        EXPECTED_HISTORICAL_NAMES
    )


# ==========================================================
# 2. Dictionary interfaces and reference preservation
# ==========================================================


def test_complete_dictionary_order(features):

    assert tuple(
        features.as_dict()
    ) == EXPECTED_FEATURE_NAMES


def test_modern_dictionary_order(features):

    assert tuple(
        features.modern_observations
    ) == EXPECTED_MODERN_NAMES


def test_historical_dictionary_order(features):

    assert tuple(
        features.historical_rankings
    ) == EXPECTED_HISTORICAL_NAMES


def test_likelihood_subsets_are_disjoint(features):

    assert set(
        features.modern_observations
    ).isdisjoint(
        features.historical_rankings
    )


def test_likelihood_subsets_exclude_base_tables(features):

    assert (
        set(features.modern_observations)
        | set(features.historical_rankings)
    ) == (
        set(EXPECTED_FEATURE_NAMES)
        - {
            "driver_event_cov",
            "df_pace",
            "df_quali",
        }
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_FEATURE_NAMES,
)
def test_feature_reference_preserved(
    features,
    synthetic_tables,
    name,
):

    assert (
        getattr(features, name)
        is synthetic_tables[name]
    )

    assert (
        features.as_dict()[name]
        is synthetic_tables[name]
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_MODERN_NAMES,
)
def test_modern_reference_preserved(
    features,
    synthetic_tables,
    name,
):

    assert (
        features.modern_observations[name]
        is synthetic_tables[name]
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_HISTORICAL_NAMES,
)
def test_historical_reference_preserved(
    features,
    synthetic_tables,
    name,
):

    assert (
        features.historical_rankings[name]
        is synthetic_tables[name]
    )


@pytest.mark.parametrize(
    "accessor",
    [
        "as_dict",
        "modern_observations",
        "historical_rankings",
    ],
)
def test_dictionary_accessors_are_independent(
    features,
    accessor,
):

    def get_dictionary():

        value = getattr(
            features,
            accessor,
        )

        return (
            value()
            if callable(value)
            else value
        )

    first = get_dictionary()

    second = get_dictionary()

    assert first is not second

    original_keys = tuple(second)

    first.clear()

    assert tuple(
        get_dictionary()
    ) == original_keys


def test_nonconsecutive_q1_index_preserved(features):

    pd.testing.assert_index_equal(
        features.q1_level.index,
        pd.Index(
            [0, 3, 6, 9, 12, 15, 18],
            dtype="int64",
        ),
        exact=True,
    )


# ==========================================================
# 3. Dynamic accounting
# ==========================================================


@pytest.mark.parametrize(
    "property_name",
    SUMMARY_PROPERTIES,
)
def test_summary_accounting(
    features,
    synthetic_tables,
    property_name,
):

    expected = expected_counts(
        synthetic_tables
    )[property_name]

    actual = getattr(
        features,
        property_name,
    )

    assert isinstance(actual, int)

    assert actual == expected


@pytest.mark.parametrize(
    "property_name",
    SUMMARY_PROPERTIES,
)
def test_empty_population_accounting(
    synthetic_tables,
    property_name,
):

    empty = FeatureTables(
        **{
            name: table.iloc[:0].copy()
            for name, table in synthetic_tables.items()
        }
    )

    assert getattr(
        empty,
        property_name,
    ) == 0


@pytest.mark.parametrize(
    "name",
    EXPECTED_FEATURE_NAMES,
)
def test_empty_population_schema(
    synthetic_tables,
    name,
):

    empty_tables = {
        key: table.iloc[:0].copy()
        for key, table in synthetic_tables.items()
    }

    empty = FeatureTables(
        **empty_tables
    )

    assert_exact(
        getattr(empty, name),
        synthetic_tables[name].iloc[:0],
    )


@pytest.mark.parametrize(
    "expanded_name",
    EXPECTED_FEATURE_NAMES,
)
def test_population_independent_accounting(
    features,
    synthetic_tables,
    expanded_name,
):

    original_counts = expected_counts(
        synthetic_tables
    )

    expanded_tables = synthetic_tables.copy()

    original_table = synthetic_tables[
        expanded_name
    ]

    expanded_tables[expanded_name] = pd.concat(
        [
            original_table,
            original_table.iloc[[0]],
        ],
        ignore_index=True,
    )

    expanded = FeatureTables(
        **expanded_tables
    )

    expanded_counts = expected_counts(
        expanded_tables
    )

    for property_name in SUMMARY_PROPERTIES:

        assert getattr(
            expanded,
            property_name,
        ) == expanded_counts[property_name]

        assert getattr(
            features,
            property_name,
        ) == original_counts[property_name]

    assert expanded.n_feature_rows == (
        features.n_feature_rows + 1
    )

    assert expanded.n_feature_cells == (
        features.n_feature_cells
        + original_table.shape[1]
    )

    modern_increment = int(
        expanded_name in EXPECTED_MODERN_NAMES
    )

    historical_increment = int(
        expanded_name in EXPECTED_HISTORICAL_NAMES
    )

    assert expanded.n_modern_observations == (
        features.n_modern_observations
        + modern_increment
    )

    assert expanded.n_historical_rankings == (
        features.n_historical_rankings
        + historical_increment
    )

    assert expanded.n_likelihood_input_rows == (
        features.n_likelihood_input_rows
        + modern_increment
        + historical_increment
    )


def test_accounting_not_cached(
    features,
    synthetic_tables,
):

    before_rows = features.n_feature_rows

    before_cells = features.n_feature_cells

    table = synthetic_tables["pace_contrast"]

    n_columns = table.shape[1]

    table.loc[len(table)] = np.zeros(
        n_columns
    )

    assert features.n_feature_rows == (
        before_rows + 1
    )

    assert features.n_feature_cells == (
        before_cells + n_columns
    )


# ==========================================================
# 4. Immutability and input protection
# ==========================================================


@pytest.mark.parametrize(
    "name",
    EXPECTED_FEATURE_NAMES,
)
def test_feature_field_reassignment_rejected(
    features,
    name,
):

    with pytest.raises(
        FrozenInstanceError
    ):

        setattr(
            features,
            name,
            pd.DataFrame(),
        )


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_DIAGNOSTIC_TYPES),
)
def test_diagnostic_field_reassignment_rejected(
    diagnostics,
    name,
):

    with pytest.raises(
        FrozenInstanceError
    ):

        setattr(
            diagnostics,
            name,
            None,
        )


def test_feature_construction_does_not_mutate_inputs(
    synthetic_tables,
):

    before = {
        name: table.copy(deep=True)
        for name, table in synthetic_tables.items()
    }

    output = FeatureTables(
        **synthetic_tables
    )

    output.as_dict()

    output.modern_observations

    output.historical_rankings

    for property_name in SUMMARY_PROPERTIES:

        getattr(
            output,
            property_name,
        )

    for name in EXPECTED_FEATURE_NAMES:

        assert_exact(
            synthetic_tables[name],
            before[name],
        )


def test_diagnostic_reference_preservation(
    diagnostics,
):

    output = FeatureBuildDiagnostics(
        base_pace=diagnostics.base_pace,
        base_quali=diagnostics.base_quali,
        familiarity=diagnostics.familiarity,
        lookup=diagnostics.lookup,
    )

    for name in EXPECTED_DIAGNOSTIC_TYPES:

        assert (
            getattr(output, name)
            is getattr(diagnostics, name)
        )


def test_canonical_lookup_identity(
    features,
    diagnostics,
):

    assert (
        features.driver_event_cov
        is diagnostics.lookup.driver_event_cov
    )


# ==========================================================
# 5. Public builder signatures
# ==========================================================


@pytest.mark.parametrize(
    "function",
    [
        build_features,
        build_features_with_diagnostics,
    ],
)
def test_builder_signature(function):

    signature = inspect.signature(
        function
    )

    assert tuple(
        signature.parameters
    ) == (
        "raw",
        "cfg",
    )

    assert (
        signature.parameters["raw"].annotation
        is RawTables
    )

    assert (
        signature.parameters["cfg"].annotation
        is Config
    )

    for parameter in signature.parameters.values():

        assert (
            parameter.default
            is inspect.Parameter.empty
        )


def test_standard_return_annotation():

    assert (
        inspect.signature(
            build_features
        ).return_annotation
        is FeatureTables
    )


def test_diagnostic_return_annotation():

    assert (
        inspect.signature(
            build_features_with_diagnostics
        ).return_annotation
        == tuple[
            FeatureTables,
            FeatureBuildDiagnostics,
        ]
    )


# ==========================================================
# 6. Mocked production orchestration
# ==========================================================


@pytest.fixture
def orchestration(raw, cfg):

    base_pace = pd.DataFrame(
        {"base_pace": [1.0, 2.0]}
    )

    base_quali = pd.DataFrame(
        {"base_quali": [3.0, 4.0, 5.0]}
    )

    pace_obs = pd.DataFrame(
        {"prepared_pace": [1.0, 2.0]}
    )

    quali_obs = pd.DataFrame(
        {"prepared_quali": [3.0, 4.0, 5.0]}
    )

    cov = pd.DataFrame(
        {
            "raceId": [1, 1],
            "driverId": [10, 20],
            "tenure_raw": [0.25, 0.75],
        }
    )

    lookup = FamiliarityLookup(
        driver_event_cov=cov,
        source_union=pd.DataFrame(),
        consistency=pd.DataFrame(),
    )

    df_pace = pd.DataFrame(
        {"centred_pace": [0.5, -0.5]}
    )

    df_quali = pd.DataFrame(
        {"centred_quali": [1.0, 0.0, -1.0]}
    )

    modern = {
        "pace_contrast": pd.DataFrame(
            {"y": [1.0, 2.0]}
        ),
        "pace_level": pd.DataFrame(
            {"y": [3.0, 4.0]}
        ),
        "q_contrast": pd.DataFrame(
            {"y": [5.0, 6.0, 7.0]}
        ),
        "q1_level": pd.DataFrame(
            {"y": [8.0, 9.0]},
            index=pd.Index(
                [2, 7],
                dtype="int64",
            ),
        ),
    }

    hist_quali = pd.DataFrame(
        {"rank_value": [1, 2, 3, 4]}
    )

    hist_race = pd.DataFrame(
        {"rank_value": [1, 2, 3]}
    )

    familiarity = Mock(
        spec=FamiliarityModel
    )

    familiarity.prepare.side_effect = [
        pace_obs,
        quali_obs,
    ]

    familiarity.build_lookup.return_value = lookup

    expected_tables = {
        "driver_event_cov": cov,
        "df_pace": df_pace,
        "df_quali": df_quali,
        **modern,
        "hist_quali": hist_quali,
        "hist_race": hist_race,
    }

    expected_diagnostics = {
        "base_pace": base_pace,
        "base_quali": base_quali,
        "familiarity": familiarity,
        "lookup": lookup,
    }

    before = {
        name: table.copy(deep=True)
        for name, table in expected_tables.items()
    }

    tracker = Mock()

    with patch.object(
        builder,
        "build_base_pace",
        return_value=base_pace,
    ) as mock_pace, patch.object(
        builder,
        "build_base_qualifying",
        return_value=base_quali,
    ) as mock_quali, patch.object(
        builder,
        "build_familiarity_model",
        return_value=familiarity,
    ) as mock_familiarity, patch.object(
        builder,
        "attach_centered_familiarity",
        side_effect=[
            df_pace,
            df_quali,
        ],
    ) as mock_attach, patch.object(
        builder,
        "build_modern_observations",
        return_value=modern,
    ) as mock_modern, patch.object(
        builder,
        "build_historical_rankings",
        return_value=(
            hist_quali,
            hist_race,
        ),
    ) as mock_historical:

        tracker.attach_mock(
            mock_pace,
            "base_pace",
        )

        tracker.attach_mock(
            mock_quali,
            "base_quali",
        )

        tracker.attach_mock(
            mock_familiarity,
            "familiarity",
        )

        tracker.attach_mock(
            familiarity.prepare,
            "prepare",
        )

        tracker.attach_mock(
            familiarity.build_lookup,
            "lookup",
        )

        tracker.attach_mock(
            mock_attach,
            "attach",
        )

        tracker.attach_mock(
            mock_modern,
            "modern",
        )

        tracker.attach_mock(
            mock_historical,
            "historical",
        )

        output, diagnostic_output = (
            build_features_with_diagnostics(
                raw,
                cfg,
            )
        )

        expected_calls = [
            call.base_pace(raw, cfg),
            call.base_quali(raw, cfg),
            call.familiarity(raw),
            call.prepare(
                base_pace,
                label="Race pace",
            ),
            call.prepare(
                base_quali,
                label="Timed qualifying",
            ),
            call.lookup(
                pace_obs,
                quali_obs,
            ),
            call.attach(
                base_pace,
                cov,
                ["raceId"],
                label="Race pace",
            ),
            call.attach(
                base_quali,
                cov,
                ["raceId", "session"],
                label="Timed qualifying",
            ),
            call.modern(
                df_pace,
                df_quali,
            ),
            call.historical(
                raw,
                cov,
                cfg,
            ),
        ]

        counts = {
            "base_pace": mock_pace.call_count,
            "base_quali": mock_quali.call_count,
            "familiarity": mock_familiarity.call_count,
            "prepare": familiarity.prepare.call_count,
            "lookup": familiarity.build_lookup.call_count,
            "attach": mock_attach.call_count,
            "modern": mock_modern.call_count,
            "historical": mock_historical.call_count,
        }

        actual_calls = list(
            tracker.mock_calls
        )

    return {
        "features": output,
        "diagnostics": diagnostic_output,
        "expected_tables": expected_tables,
        "expected_diagnostics": expected_diagnostics,
        "expected_calls": expected_calls,
        "actual_calls": actual_calls,
        "counts": counts,
        "before": before,
    }


def test_construction_call_sequence(
    orchestration,
):

    assert_call_sequence(
        orchestration["actual_calls"],
        orchestration["expected_calls"],
    )


@pytest.mark.parametrize(
    "component, expected_count",
    [
        ("base_pace", 1),
        ("base_quali", 1),
        ("familiarity", 1),
        ("prepare", 2),
        ("lookup", 1),
        ("attach", 2),
        ("modern", 1),
        ("historical", 1),
    ],
)
def test_construction_component_call_count(
    orchestration,
    component,
    expected_count,
):

    assert (
        orchestration["counts"][component]
        == expected_count
    )


def test_production_output_types(
    orchestration,
):

    assert isinstance(
        orchestration["features"],
        FeatureTables,
    )

    assert isinstance(
        orchestration["diagnostics"],
        FeatureBuildDiagnostics,
    )


@pytest.mark.parametrize(
    "name",
    EXPECTED_FEATURE_NAMES,
)
def test_production_feature_assembly(
    orchestration,
    name,
):

    assert (
        getattr(
            orchestration["features"],
            name,
        )
        is orchestration["expected_tables"][name]
    )


@pytest.mark.parametrize(
    "name",
    tuple(EXPECTED_DIAGNOSTIC_TYPES),
)
def test_production_diagnostic_assembly(
    orchestration,
    name,
):

    assert (
        getattr(
            orchestration["diagnostics"],
            name,
        )
        is orchestration["expected_diagnostics"][name]
    )


def test_production_canonical_lookup_identity(
    orchestration,
):

    assert (
        orchestration["features"].driver_event_cov
        is orchestration["diagnostics"].lookup.driver_event_cov
    )


def test_production_q1_index_preservation(
    orchestration,
):

    pd.testing.assert_index_equal(
        orchestration["features"].q1_level.index,
        pd.Index(
            [2, 7],
            dtype="int64",
        ),
        exact=True,
    )


@pytest.mark.parametrize(
    "property_name",
    SUMMARY_PROPERTIES,
)
def test_production_dynamic_accounting(
    orchestration,
    property_name,
):

    expected = expected_counts(
        orchestration["expected_tables"]
    )

    assert getattr(
        orchestration["features"],
        property_name,
    ) == expected[property_name]


@pytest.mark.parametrize(
    "name",
    EXPECTED_FEATURE_NAMES,
)
def test_production_assembly_does_not_mutate_tables(
    orchestration,
    name,
):

    assert_exact(
        orchestration["expected_tables"][name],
        orchestration["before"][name],
    )


# ==========================================================
# 7. Standard production interface
# ==========================================================


def test_standard_interface_delegates_once(
    raw,
    cfg,
    features,
    diagnostics,
):

    with patch.object(
        builder,
        "build_features_with_diagnostics",
        return_value=(
            features,
            diagnostics,
        ),
    ) as mock_builder:

        output = build_features(
            raw,
            cfg,
        )

        assert mock_builder.call_count == 1

        args, kwargs = mock_builder.call_args

        assert len(args) == 2

        assert args[0] is raw

        assert args[1] is cfg

        assert kwargs == {}

    assert output is features


def test_standard_interface_returns_only_features(
    raw,
    cfg,
    features,
    diagnostics,
):

    with patch.object(
        builder,
        "build_features_with_diagnostics",
        return_value=(
            features,
            diagnostics,
        ),
    ):

        output = build_features(
            raw,
            cfg,
        )

    assert isinstance(
        output,
        FeatureTables,
    )

    assert not isinstance(
        output,
        tuple,
    )


# ==========================================================
# 8. Error propagation
# ==========================================================


def test_diagnostic_builder_preserves_original_error(
    raw,
    cfg,
):

    failure = RuntimeError(
        "Synthetic base pace failure."
    )

    with patch.object(
        builder,
        "build_base_pace",
        side_effect=failure,
    ) as mock_pace:

        with pytest.raises(
            RuntimeError
        ) as captured:

            build_features_with_diagnostics(
                raw,
                cfg,
            )

        assert captured.value is failure

        assert mock_pace.call_count == 1


def test_builder_stops_after_base_pace_failure(
    raw,
    cfg,
):

    with patch.object(
        builder,
        "build_base_pace",
        side_effect=RuntimeError(
            "Synthetic base pace failure."
        ),
    ), patch.object(
        builder,
        "build_base_qualifying",
    ) as mock_quali, patch.object(
        builder,
        "build_familiarity_model",
    ) as mock_familiarity, patch.object(
        builder,
        "attach_centered_familiarity",
    ) as mock_attach, patch.object(
        builder,
        "build_modern_observations",
    ) as mock_modern, patch.object(
        builder,
        "build_historical_rankings",
    ) as mock_historical:

        with pytest.raises(
            RuntimeError
        ):

            build_features_with_diagnostics(
                raw,
                cfg,
            )

        for downstream in (
            mock_quali,
            mock_familiarity,
            mock_attach,
            mock_modern,
            mock_historical,
        ):

            downstream.assert_not_called()


def test_standard_builder_preserves_original_error(
    raw,
    cfg,
):

    failure = RuntimeError(
        "Synthetic shared builder failure."
    )

    with patch.object(
        builder,
        "build_features_with_diagnostics",
        side_effect=failure,
    ) as mock_builder:

        with pytest.raises(
            RuntimeError
        ) as captured:

            build_features(
                raw,
                cfg,
            )

        assert captured.value is failure

        assert mock_builder.call_count == 1
