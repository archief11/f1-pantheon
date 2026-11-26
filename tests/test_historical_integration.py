"""Round 21 numerical regression tests for historical ranking features."""

from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pantheon.config import ProjectPaths, live_config
from pantheon.data.ergast import RawTables

from pantheon.features.historical import (
    prepare_historical_results,
    build_base_historical_qualifying,
    build_base_historical_race,
    build_historical_rankings,
)


# ==========================================================
# Benchmark configuration
# ==========================================================


PATHS = ProjectPaths.discover()

REFERENCE = (
    PATHS.benchmarks_dir
    / "v2.2-live-r21"
    / "deterministic_inputs"
)

RAW_NAMES = (
    "races",
    "drivers",
    "results",
    "laps",
    "qualifying",
    "constructors",
    "status",
)

LOOKUP_NAMES = (
    "driver_ref",
    "driver_id",
    "constructor_ref",
    "status_map",
)

HISTORICAL_NAMES = (
    "hist_quali",
    "hist_race",
)

EXPECTED_SHAPES = {
    "hist_quali": (5726, 10),
    "hist_race": (2490, 11),
}

EXPECTED_BASE_SHAPES = {
    "hist_quali": (5726, 8),
    "hist_race": (2490, 9),
}

EXPECTED_RACES = {
    "hist_quali": 224,
    "hist_race": 205,
}

EXPECTED_DRIVERS = {
    "hist_quali": 134,
    "hist_race": 124,
}

EXPECTED_CONSTRUCTORS = {
    "hist_quali": 40,
    "hist_race": 39,
}

EXPECTED_MIN_FIELDS = {
    "hist_quali": 14,
    "hist_race": 8,
}

EXPECTED_MAX_FIELDS = {
    "hist_quali": 28,
    "hist_race": 20,
}

FILES = {
    f"raw/{name}": (
        REFERENCE / "raw" / f"{name}.pkl"
    )
    for name in RAW_NAMES
}

FILES.update(
    {
        f"features/{name}": (
            REFERENCE / "features" / f"{name}.pkl"
        )
        for name in (
            "driver_event_cov",
            *HISTORICAL_NAMES,
        )
    }
)

pytestmark = pytest.mark.skipif(
    not REFERENCE.exists(),
    reason="Local Round 21 benchmarks are unavailable.",
)


# ==========================================================
# Helpers and fixtures
# ==========================================================


def assert_exact(actual, expected):

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


def file_hashes():

    return {
        name: sha256(path.read_bytes()).hexdigest()
        for name, path in FILES.items()
    }


@pytest.fixture(scope="module", autouse=True)
def protect_benchmarks():

    missing = [
        str(path)
        for path in FILES.values()
        if not path.is_file()
    ]

    assert not missing, (
        f"Incomplete Round 21 benchmark: {missing}"
    )

    before = file_hashes()

    with patch(
        "requests.sessions.Session.request",
        side_effect=AssertionError(
            "Unexpected network request."
        ),
    ):

        yield

    assert file_hashes() == before


@pytest.fixture(scope="module")
def cfg():

    return live_config(
        PATHS,
        live_year=2026,
    )


@pytest.fixture(scope="module")
def raw():

    tables = {
        name: pd.read_pickle(
            FILES[f"raw/{name}"]
        )
        for name in RAW_NAMES
    }

    drivers = tables["drivers"]
    constructors = tables["constructors"]
    status = tables["status"]

    return RawTables(
        **tables,
        driver_ref=dict(
            zip(
                drivers["driverId"],
                drivers["driverRef"],
            )
        ),
        driver_id=dict(
            zip(
                drivers["driverRef"],
                drivers["driverId"],
            )
        ),
        constructor_ref=dict(
            zip(
                constructors["constructorId"],
                constructors["constructorRef"],
            )
        ),
        status_map=dict(
            zip(
                status["statusId"],
                status["status"],
            )
        ),
    )


@pytest.fixture(scope="module")
def cov():

    return pd.read_pickle(
        FILES["features/driver_event_cov"]
    )


@pytest.fixture(scope="module")
def reconstruction(raw, cov, cfg):

    raw_before = {
        name: getattr(raw, name).copy(deep=True)
        for name in RAW_NAMES
    }

    lookups_before = {
        name: getattr(raw, name).copy()
        for name in LOOKUP_NAMES
    }

    cov_before = cov.copy(deep=True)

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected pickle read during construction."
        ),
    ):

        prepared = prepare_historical_results(
            raw,
            cfg,
        )

        base_q = build_base_historical_qualifying(
            prepared
        )

        base_r = build_base_historical_race(
            prepared
        )

        hist_q, hist_r = build_historical_rankings(
            raw,
            cov,
            cfg,
        )

    return {
        "prepared": prepared,
        "base": {
            "hist_quali": base_q,
            "hist_race": base_r,
        },
        "features": {
            "hist_quali": hist_q,
            "hist_race": hist_r,
        },
        "raw_before": raw_before,
        "lookups_before": lookups_before,
        "cov_before": cov_before,
    }


@pytest.fixture(scope="module")
def references(reconstruction):

    # Frozen ranking references are loaded only after
    # the modular reconstruction has completed.

    result = {}

    for name in HISTORICAL_NAMES:

        frozen = pd.read_pickle(
            FILES[f"features/{name}"]
        )

        assert list(
            frozen.columns[-2:]
        ) == ["dy", "csy"]

        result[name] = frozen.drop(
            columns=["dy", "csy"]
        )

    return result


# ==========================================================
# 1. Canonical familiarity input
# ==========================================================


def test_canonical_familiarity_shape(cov):

    assert cov.shape == (27610, 3)


def test_canonical_familiarity_columns(cov):

    assert list(cov.columns) == [
        "raceId",
        "driverId",
        "tenure_raw",
    ]


def test_canonical_familiarity_unique(cov):

    assert not cov.duplicated(
        ["raceId", "driverId"]
    ).any()


def test_canonical_familiarity_complete(cov):

    assert cov.notna().all().all()


def test_canonical_familiarity_finite(cov):

    assert np.isfinite(
        cov["tenure_raw"].to_numpy()
    ).all()


# ==========================================================
# 2. Shared historical preprocessing
# ==========================================================


def test_prepared_result_count(reconstruction):

    assert len(
        reconstruction["prepared"]
    ) == 6504


def test_prepared_race_count(reconstruction):

    assert (
        reconstruction["prepared"]["raceId"].nunique()
        == 224
    )


def test_prepared_year_coverage(reconstruction):

    assert set(
        reconstruction["prepared"]["year"]
    ) == set(range(1982, 1996))


def test_prepared_driver_mapping(
    raw,
    reconstruction,
):

    prepared = reconstruction["prepared"]

    expected = prepared["driverId"].map(
        raw.driver_ref
    )

    pd.testing.assert_series_equal(
        prepared["driver"],
        expected.rename("driver"),
        check_exact=True,
    )


def test_prepared_status_mapping(
    raw,
    reconstruction,
):

    prepared = reconstruction["prepared"]

    expected = (
        prepared["statusId"]
        .map(raw.status_map)
        .fillna("")
        .astype(str)
        .str.lower()
    )

    pd.testing.assert_series_equal(
        prepared["status_str"],
        expected.rename("status_str"),
        check_exact=True,
    )


@pytest.mark.parametrize(
    "column",
    ["grid", "positionOrder"],
)
def test_prepared_numeric_ranks(
    reconstruction,
    column,
):

    assert pd.api.types.is_numeric_dtype(
        reconstruction["prepared"][column]
    )


# ==========================================================
# 3. Exact base feature equivalence
# ==========================================================


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_base_shape(
    reconstruction,
    name,
):

    assert (
        reconstruction["base"][name].shape
        == EXPECTED_BASE_SHAPES[name]
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_base_exact_equivalence(
    reconstruction,
    references,
    name,
):

    expected = references[name].drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )

    assert_exact(
        reconstruction["base"][name],
        expected,
    )


def test_total_base_feature_cells(reconstruction):

    assert sum(
        table.size
        for table in reconstruction["base"].values()
    ) == 68218


# ==========================================================
# 4. Exact complete historical feature equivalence
# ==========================================================


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_complete_shape(
    reconstruction,
    name,
):

    assert (
        reconstruction["features"][name].shape
        == EXPECTED_SHAPES[name]
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_complete_exact_equivalence(
    reconstruction,
    references,
    name,
):

    assert_exact(
        reconstruction["features"][name],
        references[name],
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_complete_dtypes(
    reconstruction,
    references,
    name,
):

    pd.testing.assert_series_equal(
        reconstruction["features"][name].dtypes,
        references[name].dtypes,
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_complete_column_order(
    reconstruction,
    references,
    name,
):

    assert list(
        reconstruction["features"][name].columns
    ) == list(
        references[name].columns
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_complete_index(
    reconstruction,
    references,
    name,
):

    pd.testing.assert_index_equal(
        reconstruction["features"][name].index,
        references[name].index,
        exact=True,
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_complete_no_missing_values(
    reconstruction,
    name,
):

    assert (
        reconstruction["features"][name]
        .notna()
        .all()
        .all()
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_complete_finite_numeric_values(
    reconstruction,
    name,
):

    numeric = (
        reconstruction["features"][name]
        .select_dtypes(include=[np.number])
    )

    assert np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all()


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_complete_no_model_indices(
    reconstruction,
    name,
):

    assert {
        "dy",
        "dy_a",
        "dy_b",
        "csy",
    }.isdisjoint(
        reconstruction["features"][name].columns
    )


def test_total_historical_rows(reconstruction):

    assert sum(
        len(table)
        for table in reconstruction["features"].values()
    ) == 8216


def test_total_historical_feature_cells(reconstruction):

    assert sum(
        table.size
        for table in reconstruction["features"].values()
    ) == 84650


# ==========================================================
# 5. Historical coverage and field sizes
# ==========================================================


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_historical_race_coverage(
    reconstruction,
    name,
):

    assert (
        reconstruction["features"][name]
        ["raceId"].nunique()
        == EXPECTED_RACES[name]
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_historical_driver_coverage(
    reconstruction,
    name,
):

    assert (
        reconstruction["features"][name]
        ["driverId"].nunique()
        == EXPECTED_DRIVERS[name]
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_historical_constructor_coverage(
    reconstruction,
    name,
):

    assert (
        reconstruction["features"][name]
        ["constructorId"].nunique()
        == EXPECTED_CONSTRUCTORS[name]
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_historical_year_coverage(
    reconstruction,
    name,
):

    assert set(
        reconstruction["features"][name]["year"]
    ) == set(range(1982, 1996))


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_historical_unique_contexts(
    reconstruction,
    name,
):

    assert not (
        reconstruction["features"][name]
        .duplicated(["raceId", "driverId"])
        .any()
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_historical_minimum_field(
    reconstruction,
    name,
):

    field_sizes = (
        reconstruction["features"][name]
        .groupby("raceId")["driverId"]
        .nunique()
    )

    assert field_sizes.min() == (
        EXPECTED_MIN_FIELDS[name]
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_historical_maximum_field(
    reconstruction,
    name,
):

    field_sizes = (
        reconstruction["features"][name]
        .groupby("raceId")["driverId"]
        .nunique()
    )

    assert field_sizes.max() == (
        EXPECTED_MAX_FIELDS[name]
    )


def test_qualifying_field_distribution(reconstruction):

    table = reconstruction["features"]["hist_quali"]

    distribution = (
        table.groupby("raceId")["driverId"]
        .nunique()
        .value_counts()
        .sort_index()
        .to_dict()
    )

    assert distribution == {
        14: 1,
        20: 5,
        21: 1,
        23: 2,
        24: 16,
        25: 23,
        26: 167,
        27: 8,
        28: 1,
    }


def test_race_field_distribution(reconstruction):

    table = reconstruction["features"]["hist_race"]

    distribution = (
        table.groupby("raceId")["driverId"]
        .nunique()
        .value_counts()
        .sort_index()
        .to_dict()
    )

    assert distribution == {
        8: 11,
        9: 20,
        10: 33,
        11: 27,
        12: 36,
        13: 22,
        14: 14,
        15: 13,
        16: 16,
        17: 8,
        18: 2,
        19: 2,
        20: 1,
    }


# ==========================================================
# 6. Independent eligibility checks
# ==========================================================


def test_qualifying_positive_grid_selection(
    reconstruction,
):

    prepared = reconstruction["prepared"]

    eligible = prepared.loc[
        prepared["grid"].notna()
        & prepared["grid"].gt(0)
    ]

    assert len(eligible) == 5726

    assert not eligible.duplicated(
        ["raceId", "driverId"]
    ).any()


def test_qualifying_no_field_exclusions(
    reconstruction,
):

    prepared = reconstruction["prepared"]

    eligible = prepared.loc[
        prepared["grid"].notna()
        & prepared["grid"].gt(0)
    ]

    field_sizes = eligible.groupby(
        "raceId"
    )["driverId"].nunique()

    assert field_sizes.ge(10).all()


def test_race_pre_field_selection(
    reconstruction,
):

    prepared = reconstruction["prepared"]

    eligible = prepared.loc[
        prepared["status_str"].str.fullmatch(
            r"finished|\+\d+\s+laps?",
            na=False,
        )
        & prepared["positionOrder"].notna()
        & prepared["positionOrder"].gt(0)
    ]

    assert len(eligible) == 2610

    assert eligible["raceId"].nunique() == 224

    assert not eligible.duplicated(
        ["raceId", "driverId"]
    ).any()


def test_race_field_exclusions(
    reconstruction,
):

    prepared = reconstruction["prepared"]

    eligible = prepared.loc[
        prepared["status_str"].str.fullmatch(
            r"finished|\+\d+\s+laps?",
            na=False,
        )
        & prepared["positionOrder"].notna()
        & prepared["positionOrder"].gt(0)
    ]

    sizes = eligible.groupby(
        "raceId"
    )["driverId"].transform("nunique")

    excluded = eligible.loc[
        sizes.lt(8)
    ]

    assert len(excluded) == 120

    assert excluded["raceId"].nunique() == 19


def test_race_status_distribution(reconstruction):

    table = reconstruction["features"]["hist_race"]

    assert table["status_str"].value_counts().to_dict() == {
        "finished": 872,
        "+1 lap": 682,
        "+2 laps": 473,
        "+3 laps": 241,
        "+4 laps": 122,
        "+5 laps": 51,
        "+6 laps": 35,
        "+7 laps": 13,
        "+8 laps": 1,
    }


# ==========================================================
# 7. Original ranking semantics
# ==========================================================


@pytest.mark.parametrize(
    "name,rank_column",
    [
        ("hist_quali", "grid"),
        ("hist_race", "positionOrder"),
    ],
)
def test_original_rank_values(
    reconstruction,
    name,
    rank_column,
):

    table = reconstruction["features"][name]

    np.testing.assert_array_equal(
        table["rank_value"],
        table[rank_column],
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_positive_rank_values(
    reconstruction,
    name,
):

    assert (
        reconstruction["features"][name]
        ["rank_value"].gt(0).all()
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_rank_order(
    reconstruction,
    name,
):

    table = reconstruction["features"][name]

    assert table["raceId"].is_monotonic_increasing

    for _, group in table.groupby("raceId"):

        assert group["rank_value"].is_monotonic_increasing


@pytest.mark.parametrize(
    "name,expected",
    [
        ("hist_quali", 34),
        ("hist_race", 0),
    ],
)
def test_tied_rank_rows(
    reconstruction,
    name,
    expected,
):

    table = reconstruction["features"][name]

    tied = table.duplicated(
        ["raceId", "rank_value"],
        keep=False,
    )

    assert int(tied.sum()) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("hist_quali", 19),
        ("hist_race", 60),
    ],
)
def test_nonconsecutive_rank_groups(
    reconstruction,
    name,
    expected,
):

    table = reconstruction["features"][name]

    count = 0

    for _, group in table.groupby("raceId"):

        ranks = group["rank_value"].to_numpy()

        consecutive = np.arange(
            1,
            len(ranks) + 1,
        )

        if not np.array_equal(
            ranks,
            consecutive,
        ):

            count += 1

    assert count == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("hist_quali", 29),
        ("hist_race", 20),
    ],
)
def test_maximum_original_rank(
    reconstruction,
    name,
    expected,
):

    assert (
        reconstruction["features"][name]
        ["rank_value"].max()
        == expected
    )


# ==========================================================
# 8. Independent familiarity arithmetic
# ==========================================================


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_raw_familiarity_exact(
    reconstruction,
    cov,
    name,
):

    table = reconstruction["features"][name]

    lookup = cov.set_index(
        ["raceId", "driverId"]
    )["tenure_raw"]

    keys = pd.MultiIndex.from_frame(
        table[["raceId", "driverId"]]
    )

    expected = lookup.reindex(
        keys
    ).to_numpy()

    np.testing.assert_array_equal(
        table["tenure_raw"].to_numpy(),
        expected,
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_centred_familiarity_exact(
    reconstruction,
    name,
):

    table = reconstruction["features"][name]

    expected = (
        table["tenure_raw"]
        - table.groupby("raceId")
        ["tenure_raw"].transform("mean")
    )

    np.testing.assert_array_equal(
        table["tenure_c"].to_numpy(),
        expected.to_numpy(),
    )


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_centred_group_means(
    reconstruction,
    name,
):

    table = reconstruction["features"][name]

    means = table.groupby(
        "raceId"
    )["tenure_c"].mean()

    assert means.abs().max() < 1e-12


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_familiarity_attachment_preserves_base(
    reconstruction,
    name,
):

    actual = reconstruction["features"][name].drop(
        columns=[
            "tenure_raw",
            "tenure_c",
        ]
    )

    assert_exact(
        actual,
        reconstruction["base"][name],
    )


def test_total_historical_familiarity_cells(
    reconstruction,
):

    assert sum(
        table[
            ["tenure_raw", "tenure_c"]
        ].size
        for table in reconstruction["features"].values()
    ) == 16432


# ==========================================================
# 9. Historical population consistency
# ==========================================================


@pytest.fixture(scope="module")
def overlap(reconstruction):

    features = reconstruction["features"]

    return features["hist_quali"][
        [
            "raceId",
            "driverId",
            "tenure_raw",
            "tenure_c",
        ]
    ].merge(
        features["hist_race"][
            [
                "raceId",
                "driverId",
                "tenure_raw",
                "tenure_c",
            ]
        ],
        on=["raceId", "driverId"],
        suffixes=("_q", "_r"),
        validate="one_to_one",
    )


def test_all_race_contexts_in_qualifying(overlap):

    assert len(overlap) == 2490


def test_qualifying_only_context_count(
    reconstruction,
    overlap,
):

    assert (
        len(reconstruction["features"]["hist_quali"])
        - len(overlap)
    ) == 3236


def test_shared_raw_familiarity_exact(overlap):

    np.testing.assert_array_equal(
        overlap["tenure_raw_q"],
        overlap["tenure_raw_r"],
    )


def test_population_specific_centred_values(overlap):

    difference = (
        overlap["tenure_c_q"]
        - overlap["tenure_c_r"]
    ).abs()

    assert difference.gt(1e-12).all()


def test_maximum_population_centring_difference(
    overlap,
):

    difference = (
        overlap["tenure_c_q"]
        - overlap["tenure_c_r"]
    ).abs()

    assert float(
        difference.max()
    ) == 0.32390535868869397


# ==========================================================
# 10. Failure behaviour
# ==========================================================


def test_missing_familiarity_rejected(
    raw,
    cov,
    cfg,
    reconstruction,
):

    first = (
        reconstruction["features"]["hist_quali"]
        .iloc[0]
    )

    incomplete = cov.loc[
        ~(
            cov["raceId"].eq(first["raceId"])
            & cov["driverId"].eq(first["driverId"])
        )
    ].copy()

    assert len(incomplete) == len(cov) - 1

    with pytest.raises(
        RuntimeError,
        match="Historical qualifying",
    ):

        build_historical_rankings(
            raw,
            incomplete,
            cfg,
        )


def test_duplicate_familiarity_rejected(
    raw,
    cov,
    cfg,
):

    duplicate = pd.concat(
        [
            cov,
            cov.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(pd.errors.MergeError):

        build_historical_rankings(
            raw,
            duplicate,
            cfg,
        )


# ==========================================================
# 11. Determinism and input protection
# ==========================================================


@pytest.fixture(scope="module")
def repeated(raw, cov, cfg, reconstruction):

    with patch(
        "pandas.read_pickle",
        side_effect=AssertionError(
            "Unexpected pickle read."
        ),
    ):

        hist_q, hist_r = build_historical_rankings(
            raw,
            cov,
            cfg,
        )

    return {
        "hist_quali": hist_q,
        "hist_race": hist_r,
    }


@pytest.mark.parametrize(
    "name",
    HISTORICAL_NAMES,
)
def test_deterministic_repeat(
    reconstruction,
    repeated,
    name,
):

    assert_exact(
        repeated[name],
        reconstruction["features"][name],
    )


@pytest.mark.parametrize(
    "name",
    RAW_NAMES,
)
def test_raw_tables_unchanged(
    raw,
    reconstruction,
    repeated,
    name,
):

    assert_exact(
        getattr(raw, name),
        reconstruction["raw_before"][name],
    )


@pytest.mark.parametrize(
    "name",
    LOOKUP_NAMES,
)
def test_lookup_dictionaries_unchanged(
    raw,
    reconstruction,
    repeated,
    name,
):

    assert (
        getattr(raw, name)
        == reconstruction["lookups_before"][name]
    )


def test_canonical_familiarity_unchanged(
    cov,
    reconstruction,
    repeated,
):

    assert_exact(
        cov,
        reconstruction["cov_before"],
    )
