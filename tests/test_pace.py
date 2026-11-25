from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pantheon.config import Config

from pantheon.features.pace import (
    PACE_COLUMNS,
    build_base_pace,
    build_lap_relative_pace,
)


# ==========================================================
# Fixtures and synthetic data construction
# ==========================================================


@pytest.fixture
def cfg():
    return Config(
        data_dir="unused",
        output_dir="unused",
        ceiling_year=2026,
    )


def make_raw(
    *,
    n_drivers=10,
    n_laps=30,
    year=2026,
    race_id=100,
    offsets=None,
):
    """
    Construct a minimal synthetic race.

    All drivers experience the same lap-dependent variation,
    with driver-specific pace offsets measured in seconds.
    """

    if offsets is None:
        offsets = np.arange(
            n_drivers,
            dtype=float,
        )

    assert len(offsets) == n_drivers

    races = pd.DataFrame(
        {
            "raceId": [race_id],
            "year": [year],
        }
    )

    results = pd.DataFrame(
        {
            "raceId": [race_id] * n_drivers,
            "driverId": list(
                range(1, n_drivers + 1)
            ),
            "constructorId": [
                100 + (i // 2)
                for i in range(n_drivers)
            ],
        }
    )

    rows = []

    for lap in range(1, n_laps + 1):

        common_time = 90.0 + 0.1 * lap

        for i, offset in enumerate(offsets):

            rows.append(
                {
                    "raceId": race_id,
                    "driverId": i + 1,
                    "lap": lap,
                    "milliseconds": int(
                        round(
                            (common_time + offset)
                            * 1000.0
                        )
                    ),
                }
            )

    laps = pd.DataFrame(
        rows,
        columns=[
            "raceId",
            "driverId",
            "lap",
            "milliseconds",
        ],
    )

    driver_ref = {
        i: f"driver_{i}"
        for i in range(1, n_drivers + 1)
    }

    return SimpleNamespace(
        races=races,
        results=results,
        laps=laps,
        driver_ref=driver_ref,
    )


# ==========================================================
# Output structure
# ==========================================================


def test_base_pace_columns(cfg):

    actual = build_base_pace(
        make_raw(),
        cfg,
    )

    assert actual.columns.tolist() == list(
        PACE_COLUMNS
    )


def test_base_pace_shape(cfg):

    actual = build_base_pace(
        make_raw(),
        cfg,
    )

    assert actual.shape == (10, 8)


def test_base_pace_identifiers(cfg):

    actual = build_base_pace(
        make_raw(),
        cfg,
    )

    assert actual["raceId"].eq(100).all()

    assert actual["year"].eq(2026).all()

    assert actual["driverId"].tolist() == list(
        range(1, 11)
    )

    assert actual["driver"].tolist() == [
        f"driver_{i}"
        for i in range(1, 11)
    ]


def test_base_pace_column_types(cfg):

    actual = build_base_pace(
        make_raw(),
        cfg,
    )

    integer_cols = [
        "raceId",
        "year",
        "driverId",
        "constructorId",
        "n_comparable_laps",
    ]

    float_cols = [
        "y_pace",
        "pace_weight",
    ]

    for col in integer_cols:

        assert actual[col].dtype == np.dtype(
            "int64"
        )

    for col in float_cols:

        assert actual[col].dtype == np.dtype(
            "float64"
        )


def test_empty_result_preserves_columns(cfg):

    raw = make_raw(n_drivers=9)

    actual = build_base_pace(raw, cfg)

    assert actual.empty

    assert actual.columns.tolist() == list(
        PACE_COLUMNS
    )


# ==========================================================
# Modern season boundaries
# ==========================================================


@pytest.mark.parametrize(
    "year,expected_rows",
    [
        (1982, 0),
        (1995, 0),
        (1996, 10),
        (2005, 10),
        (2025, 10),
        (2026, 10),
        (2027, 0),
    ],
)
def test_modern_season_boundaries(
    cfg,
    year,
    expected_rows,
):

    actual = build_base_pace(
        make_raw(year=year),
        cfg,
    )

    assert len(actual) == expected_rows


def test_configurable_ceiling_year(cfg):

    historical_cfg = replace(
        cfg,
        ceiling_year=2025,
    )

    actual = build_base_pace(
        make_raw(year=2026),
        historical_cfg,
    )

    assert actual.empty


def test_configurable_modern_floor(cfg):

    modified_cfg = replace(
        cfg,
        modern_floor_year=2000,
    )

    actual = build_base_pace(
        make_raw(year=1999),
        modified_cfg,
    )

    assert actual.empty


# ==========================================================
# Lap time conversion and filtering
# ==========================================================


@pytest.mark.parametrize(
    "invalid_time",
    [
        None,
        np.nan,
        "invalid",
        r"\N",
        0,
        -1000,
        39999,
        40000,
    ],
)
def test_invalid_lap_times_removed(
    cfg,
    invalid_time,
):

    raw = make_raw(n_laps=13)

    raw.laps["milliseconds"] = (
        raw.laps["milliseconds"].astype(object)
    )

    mask = (
        raw.laps["driverId"].eq(1)
        & raw.laps["lap"].eq(1)
    )

    raw.laps.loc[
        mask,
        "milliseconds",
    ] = invalid_time

    actual = build_base_pace(raw, cfg)

    assert len(actual) == 10

    counts = actual.set_index(
        "driverId"
    )["n_comparable_laps"]

    assert counts.loc[1] == 12

    assert counts.drop(1).eq(13).all()


def test_lap_time_strictly_above_40_seconds(cfg):

    raw = make_raw(n_laps=12)

    raw.laps.loc[
        raw.laps["driverId"].eq(1)
        & raw.laps["lap"].eq(1),
        "milliseconds",
    ] = 40001

    actual = build_base_pace(raw, cfg)

    assert len(actual) == 10

    assert actual[
        "n_comparable_laps"
    ].eq(12).all()


def test_numeric_string_lap_times(cfg):

    raw = make_raw()

    expected = build_base_pace(
        raw,
        cfg,
    )

    raw.laps["milliseconds"] = (
        raw.laps["milliseconds"].astype(str)
    )

    actual = build_base_pace(
        raw,
        cfg,
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
    )


# ==========================================================
# Comparable lap field requirements
# ==========================================================


@pytest.mark.parametrize(
    "drivers_on_first_lap,expected_first_lap",
    [
        (7, False),
        (8, True),
        (9, True),
        (10, True),
    ],
)
def test_minimum_drivers_per_lap(
    cfg,
    drivers_on_first_lap,
    expected_first_lap,
):

    raw = make_raw(n_laps=13)

    remove = (
        raw.laps["lap"].eq(1)
        & raw.laps["driverId"].gt(
            drivers_on_first_lap
        )
    )

    raw.laps = raw.laps.loc[
        ~remove
    ].copy()

    actual = build_base_pace(raw, cfg)

    assert len(actual) == 10

    counts = actual.set_index(
        "driverId"
    )["n_comparable_laps"]

    for driver_id in range(1, 11):

        expected = 12

        if (
            expected_first_lap
            and driver_id <= drivers_on_first_lap
        ):
            expected = 13

        assert counts.loc[driver_id] == expected


def test_lap_coverage_counts_distinct_drivers(cfg):

    raw = make_raw(n_laps=13)

    remove = (
        raw.laps["lap"].eq(1)
        & raw.laps["driverId"].gt(7)
    )

    raw.laps = raw.laps.loc[
        ~remove
    ].copy()

    duplicate = raw.laps.loc[
        raw.laps["lap"].eq(1)
        & raw.laps["driverId"].eq(1)
    ]

    raw.laps = pd.concat(
        [raw.laps, duplicate],
        ignore_index=True,
    )

    actual = build_base_pace(raw, cfg)

    assert len(actual) == 10

    assert actual[
        "n_comparable_laps"
    ].eq(12).all()


def test_configurable_minimum_drivers_per_lap(cfg):

    raw = make_raw(n_laps=13)

    remove = (
        raw.laps["lap"].eq(1)
        & raw.laps["driverId"].gt(7)
    )

    raw.laps = raw.laps.loc[
        ~remove
    ].copy()

    modified_cfg = replace(
        cfg,
        min_drivers_per_lap=7,
    )

    actual = build_base_pace(
        raw,
        modified_cfg,
    )

    counts = actual.set_index(
        "driverId"
    )["n_comparable_laps"]

    assert counts.loc[
        list(range(1, 8))
    ].eq(13).all()

    assert counts.loc[
        [8, 9, 10]
    ].eq(12).all()


# ==========================================================
# Minimum comparable laps and field size
# ==========================================================


@pytest.mark.parametrize(
    "n_laps,expected_rows",
    [
        (0, 0),
        (1, 0),
        (11, 0),
        (12, 10),
        (13, 10),
        (30, 10),
    ],
)
def test_minimum_comparable_laps(
    cfg,
    n_laps,
    expected_rows,
):

    actual = build_base_pace(
        make_raw(n_laps=n_laps),
        cfg,
    )

    assert len(actual) == expected_rows


def test_driver_below_lap_threshold_removed(cfg):

    raw = make_raw(
        n_drivers=11,
        n_laps=12,
    )

    remove = (
        raw.laps["driverId"].eq(11)
        & raw.laps["lap"].eq(1)
    )

    raw.laps = raw.laps.loc[
        ~remove
    ].copy()

    actual = build_base_pace(raw, cfg)

    assert len(actual) == 10

    assert 11 not in actual[
        "driverId"
    ].to_numpy()


def test_configurable_minimum_clean_laps(cfg):

    modified_cfg = replace(
        cfg,
        min_clean_laps=13,
    )

    actual = build_base_pace(
        make_raw(n_laps=12),
        modified_cfg,
    )

    assert actual.empty


@pytest.mark.parametrize(
    "n_drivers,expected_rows",
    [
        (7, 0),
        (8, 0),
        (9, 0),
        (10, 10),
        (11, 11),
        (20, 20),
    ],
)
def test_minimum_field_size(
    cfg,
    n_drivers,
    expected_rows,
):

    actual = build_base_pace(
        make_raw(n_drivers=n_drivers),
        cfg,
    )

    assert len(actual) == expected_rows


def test_field_size_applied_after_driver_filter(cfg):

    raw = make_raw(
        n_drivers=10,
        n_laps=12,
    )

    remove = (
        raw.laps["driverId"].eq(10)
        & raw.laps["lap"].eq(1)
    )

    raw.laps = raw.laps.loc[
        ~remove
    ].copy()

    actual = build_base_pace(raw, cfg)

    assert actual.empty


def test_configurable_minimum_field_size(cfg):

    modified_cfg = replace(
        cfg,
        min_field_drivers=9,
    )

    actual = build_base_pace(
        make_raw(n_drivers=9),
        modified_cfg,
    )

    assert len(actual) == 9


# ==========================================================
# Statistical pace construction
# ==========================================================


def test_faster_driver_receives_higher_score(cfg):

    actual = build_base_pace(
        make_raw(),
        cfg,
    )

    scores = actual["y_pace"].to_numpy()

    assert np.all(
        np.diff(scores) < 0.0
    )


def test_known_robust_standardisation(cfg):

    offsets = np.arange(
        10,
        dtype=float,
    )

    actual = build_base_pace(
        make_raw(offsets=offsets),
        cfg,
    )

    # Field median offset is 4.5 seconds.
    # The median absolute deviation is 2.5 seconds.
    # Robust scale is 1.4826 * MAD.

    expected = (
        4.5 - offsets
    ) / (1.4826 * 2.5)

    np.testing.assert_allclose(
        actual["y_pace"].to_numpy(),
        expected,
        rtol=0.0,
        atol=1.0e-12,
    )


def test_unclipped_scores_are_mean_centered(cfg):

    actual = build_base_pace(
        make_raw(),
        cfg,
    )

    assert abs(
        actual["y_pace"].mean()
    ) < 1.0e-12


def test_identical_driver_pace_produces_zero_scores(cfg):

    actual = build_base_pace(
        make_raw(
            offsets=np.zeros(10)
        ),
        cfg,
    )

    np.testing.assert_array_equal(
        actual["y_pace"].to_numpy(),
        np.zeros(10),
    )


def test_common_lap_variation_does_not_change_pace(cfg):

    raw = make_raw()

    expected = build_base_pace(
        raw,
        cfg,
    )

    raw.laps["milliseconds"] += (
        raw.laps["lap"] % 5
    ) * 10000

    actual = build_base_pace(
        raw,
        cfg,
    )

    np.testing.assert_allclose(
        actual["y_pace"].to_numpy(),
        expected["y_pace"].to_numpy(),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_median_residual_resists_single_slow_lap(cfg):

    raw = make_raw(n_laps=30)

    expected = build_base_pace(
        raw,
        cfg,
    )

    raw.laps.loc[
        raw.laps["driverId"].eq(1)
        & raw.laps["lap"].eq(1),
        "milliseconds",
    ] += 30000

    actual = build_base_pace(
        raw,
        cfg,
    )

    np.testing.assert_allclose(
        actual["y_pace"].to_numpy(),
        expected["y_pace"].to_numpy(),
        rtol=0.0,
        atol=1.0e-12,
    )


@pytest.mark.parametrize(
    "outlier_offset,expected_bound",
    [
        (100.0, -4.0),
        (-20.0, 4.0),
    ],
)
def test_pace_score_clipping(
    cfg,
    outlier_offset,
    expected_bound,
):

    offsets = np.arange(
        10,
        dtype=float,
    )

    offsets[-1] = outlier_offset

    actual = build_base_pace(
        make_raw(offsets=offsets),
        cfg,
    )

    outlier_score = actual.loc[
        actual["driverId"].eq(10),
        "y_pace",
    ].iloc[0]

    assert outlier_score == expected_bound

    assert actual["y_pace"].between(
        -4.0,
        4.0,
    ).all()


def test_mean_centering_precedes_clipping(cfg):

    offsets = np.array(
        [
            0.0, 1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0, 100.0,
        ]
    )

    actual = build_base_pace(
        make_raw(offsets=offsets),
        cfg,
    )

    raw_scores = -offsets

    median = np.median(raw_scores)

    mad = np.median(
        np.abs(raw_scores - median)
    )

    scaled = (
        raw_scores - median
    ) / (1.4826 * mad)

    expected = np.clip(
        scaled - scaled.mean(),
        -4.0,
        4.0,
    )

    np.testing.assert_allclose(
        actual["y_pace"].to_numpy(),
        expected,
        rtol=0.0,
        atol=1.0e-12,
    )

    # Production deliberately does not re-centre
    # after clipping.

    assert abs(
        actual["y_pace"].mean()
    ) > 1.0e-6


# ==========================================================
# Reliability weights
# ==========================================================


@pytest.mark.parametrize(
    "n_laps,expected_weight",
    [
        (12, 0.60),
        (15, 0.60),
        (18, 0.60),
        (19, 19.0 / 30.0),
        (24, 0.80),
        (30, 1.00),
        (36, 1.20),
        (41, 41.0 / 30.0),
        (42, 1.40),
        (50, 1.40),
        (70, 1.40),
    ],
)
def test_reliability_weight_formula(
    cfg,
    n_laps,
    expected_weight,
):

    actual = build_base_pace(
        make_raw(n_laps=n_laps),
        cfg,
    )

    np.testing.assert_array_equal(
        actual["pace_weight"].to_numpy(),
        np.full(
            10,
            expected_weight,
        ),
    )


def test_driver_specific_reliability(cfg):

    raw = make_raw(n_laps=50)

    remove = (
        raw.laps["driverId"].eq(1)
        & raw.laps["lap"].gt(24)
    )

    raw.laps = raw.laps.loc[
        ~remove
    ].copy()

    actual = build_base_pace(raw, cfg)

    weights = actual.set_index(
        "driverId"
    )["pace_weight"]

    assert weights.loc[1] == 0.80

    assert weights.drop(1).eq(1.40).all()


# ==========================================================
# Metadata and join behaviour
# ==========================================================


def test_duplicate_result_rows_do_not_duplicate_laps(cfg):

    raw = make_raw()

    expected = build_base_pace(
        raw,
        cfg,
    )

    raw.results = pd.concat(
        [
            raw.results,
            raw.results.iloc[[0]],
        ],
        ignore_index=True,
    )

    actual = build_base_pace(
        raw,
        cfg,
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )


def test_laps_without_matching_result_are_excluded(cfg):

    raw = make_raw(n_drivers=11)

    raw.results = raw.results.loc[
        raw.results["driverId"].ne(11)
    ].copy()

    actual = build_base_pace(raw, cfg)

    assert len(actual) == 10

    assert 11 not in actual[
        "driverId"
    ].to_numpy()


def test_laps_without_matching_race_are_excluded(cfg):

    raw = make_raw()

    expected = build_base_pace(
        raw,
        cfg,
    )

    extra_laps = raw.laps.copy()

    extra_laps["raceId"] = 999

    raw.laps = pd.concat(
        [
            raw.laps,
            extra_laps,
        ],
        ignore_index=True,
    )

    actual = build_base_pace(raw, cfg)

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )


def test_missing_driver_ref_uses_string_identifier(cfg):

    raw = make_raw()

    del raw.driver_ref[1]

    actual = build_base_pace(raw, cfg)

    driver = actual.loc[
        actual["driverId"].eq(1),
        "driver",
    ].iloc[0]

    assert driver == "1"


# ==========================================================
# Independent race construction
# ==========================================================


def test_multiple_races_are_standardised_independently(cfg):

    raw_a = make_raw(
        race_id=100,
        offsets=np.arange(10, dtype=float),
    )

    raw_b = make_raw(
        race_id=101,
        offsets=2.0 * np.arange(
            10,
            dtype=float,
        ),
    )

    expected_a = build_base_pace(
        raw_a,
        cfg,
    )

    expected_b = build_base_pace(
        raw_b,
        cfg,
    )

    combined = SimpleNamespace(
        races=pd.concat(
            [raw_a.races, raw_b.races],
            ignore_index=True,
        ),
        results=pd.concat(
            [raw_a.results, raw_b.results],
            ignore_index=True,
        ),
        laps=pd.concat(
            [raw_a.laps, raw_b.laps],
            ignore_index=True,
        ),
        driver_ref=raw_a.driver_ref.copy(),
    )

    actual = build_base_pace(
        combined,
        cfg,
    )

    expected = pd.concat(
        [expected_a, expected_b],
        ignore_index=True,
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )


# ==========================================================
# Determinism and mutation protection
# ==========================================================


def test_repeat_build_is_exact(cfg):

    raw = make_raw()

    first = build_base_pace(raw, cfg)

    second = build_base_pace(raw, cfg)

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=True,
        check_dtype=True,
    )


def test_shuffled_inputs_preserve_output(cfg):

    raw = make_raw()

    expected = build_base_pace(
        raw,
        cfg,
    )

    raw.laps = raw.laps.sample(
        frac=1.0,
        random_state=42,
    )

    raw.results = raw.results.sample(
        frac=1.0,
        random_state=42,
    )

    actual = build_base_pace(
        raw,
        cfg,
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
    )


def test_base_pace_does_not_mutate_inputs(cfg):

    raw = make_raw()

    before = {
        name: getattr(raw, name).copy(
            deep=True
        )
        for name in [
            "races",
            "results",
            "laps",
        ]
    }

    driver_ref_before = raw.driver_ref.copy()

    build_base_pace(raw, cfg)

    for name, expected in before.items():

        pd.testing.assert_frame_equal(
            getattr(raw, name),
            expected,
            check_exact=True,
            check_dtype=True,
        )

    assert raw.driver_ref == driver_ref_before


# ==========================================================
# Integrated pace builder
# ==========================================================


def make_familiarity_lookup():

    return pd.DataFrame(
        {
            "raceId": [100] * 10,
            "driverId": list(range(1, 11)),
            "tenure_raw": np.linspace(
                0.0,
                1.0,
                10,
            ),
        }
    )


def test_integrated_pace_columns(cfg):

    actual = build_lap_relative_pace(
        make_raw(),
        make_familiarity_lookup(),
        cfg,
    )

    assert actual.columns.tolist() == (
        list(PACE_COLUMNS)
        + ["tenure_raw", "tenure_c"]
    )


def test_integrated_pace_preserves_base_observations(cfg):

    raw = make_raw()

    expected = build_base_pace(
        raw,
        cfg,
    )

    actual = build_lap_relative_pace(
        raw,
        make_familiarity_lookup(),
        cfg,
    )

    pd.testing.assert_frame_equal(
        actual[list(PACE_COLUMNS)],
        expected,
        check_exact=True,
        check_dtype=True,
    )


def test_integrated_pace_familiarity_values(cfg):

    cov = make_familiarity_lookup()

    actual = build_lap_relative_pace(
        make_raw(),
        cov,
        cfg,
    )

    expected_raw = cov[
        "tenure_raw"
    ].to_numpy()

    np.testing.assert_array_equal(
        actual["tenure_raw"].to_numpy(),
        expected_raw,
    )

    np.testing.assert_allclose(
        actual["tenure_c"].to_numpy(),
        expected_raw - expected_raw.mean(),
        rtol=0.0,
        atol=1.0e-15,
    )


def test_integrated_pace_missing_familiarity_rejected(cfg):

    cov = make_familiarity_lookup().iloc[
        1:
    ].copy()

    with pytest.raises(
        RuntimeError,
        match="Race pace",
    ):

        build_lap_relative_pace(
            make_raw(),
            cov,
            cfg,
        )


def test_integrated_pace_duplicate_familiarity_rejected(cfg):

    cov = make_familiarity_lookup()

    cov = pd.concat(
        [cov, cov.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        pd.errors.MergeError
    ):

        build_lap_relative_pace(
            make_raw(),
            cov,
            cfg,
        )


def test_integrated_pace_does_not_mutate_lookup(cfg):

    cov = make_familiarity_lookup()

    before = cov.copy(deep=True)

    build_lap_relative_pace(
        make_raw(),
        cov,
        cfg,
    )

    pd.testing.assert_frame_equal(
        cov,
        before,
        check_exact=True,
        check_dtype=True,
    )
