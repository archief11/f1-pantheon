from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pantheon.config import Config

from pantheon.features.qualifying import (
    QUALIFYING_COLUMNS,
    QUALIFYING_SESSIONS,
    build_base_qualifying,
    build_timed_qualifying,
)


# ==========================================================
# Synthetic fixtures and helpers
# ==========================================================


@pytest.fixture
def cfg():

    return Config(
        data_dir="unused",
        output_dir="unused",
        modern_floor_year=1996,
        ceiling_year=2026,
    )


def make_raw(
    *,
    race_id=100,
    year=2026,
    n_drivers=10,
    q1_count=None,
    q2_count=7,
    q3_count=5,
):

    if q1_count is None:

        q1_count = n_drivers

    rows = []

    for i in range(n_drivers):

        rows.append(
            {
                "qualifyId": i + 1,
                "raceId": race_id,
                "driverId": i + 1,
                "constructorId": i // 2 + 1,
                "number": i + 1,
                "position": i + 1,
                "q1": (
                    f"{80.0 + i * 0.2:.3f}"
                    if i < q1_count
                    else r"\N"
                ),
                "q2": (
                    f"{79.0 + i * 0.2:.3f}"
                    if i < q2_count
                    else r"\N"
                ),
                "q3": (
                    f"{78.0 + i * 0.2:.3f}"
                    if i < q3_count
                    else r"\N"
                ),
            }
        )

    return SimpleNamespace(
        races=pd.DataFrame(
            {
                "raceId": [race_id],
                "year": [year],
            }
        ),
        qualifying=pd.DataFrame(rows),
        driver_ref={
            i + 1: f"driver_{i + 1}"
            for i in range(n_drivers)
        },
    )


def make_cov(raw):

    keys = raw.qualifying[
        ["raceId", "driverId"]
    ].drop_duplicates()

    cov = keys.reset_index(drop=True)

    cov["tenure_raw"] = (
        cov["driverId"].astype(float) / 20.0
    )

    return cov


@pytest.fixture
def raw():

    return make_raw()


# ==========================================================
# Output schema and basic construction
# ==========================================================


def test_qualifying_column_constant():

    assert QUALIFYING_COLUMNS == (
        "raceId",
        "year",
        "session",
        "driverId",
        "driver",
        "constructorId",
        "y_quali",
        "quali_weight",
    )


def test_qualifying_session_constant():

    assert QUALIFYING_SESSIONS == (
        "q1",
        "q2",
        "q3",
    )


def test_base_qualifying_schema(raw, cfg):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert tuple(result.columns) == QUALIFYING_COLUMNS

    assert result.shape == (22, 8)

    assert isinstance(
        result.index,
        pd.RangeIndex,
    )


@pytest.mark.parametrize(
    "column,expected_dtype",
    [
        ("raceId", "int64"),
        ("year", "int64"),
        ("session", "object"),
        ("driverId", "int64"),
        ("driver", "object"),
        ("constructorId", "int64"),
        ("y_quali", "float64"),
        ("quali_weight", "float64"),
    ],
)
def test_base_qualifying_dtypes(
    raw,
    cfg,
    column,
    expected_dtype,
):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert str(
        result[column].dtype
    ) == expected_dtype


def test_base_has_no_familiarity_columns(
    raw,
    cfg,
):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert "tenure_raw" not in result

    assert "tenure_c" not in result


def test_empty_qualifying_input(raw, cfg):

    raw.qualifying = (
        raw.qualifying.iloc[0:0].copy()
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert result.empty

    assert tuple(result.columns) == QUALIFYING_COLUMNS


def test_all_sessions_rejected(cfg):

    raw = make_raw(
        q1_count=7,
        q2_count=4,
        q3_count=4,
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert result.empty

    assert tuple(result.columns) == QUALIFYING_COLUMNS


# ==========================================================
# Modern season restrictions
# ==========================================================


@pytest.mark.parametrize(
    "year,expected_rows",
    [
        (1982, 0),
        (1995, 0),
        (1996, 22),
        (2005, 22),
        (2025, 22),
        (2026, 22),
        (2027, 0),
    ],
)
def test_modern_year_bounds(
    cfg,
    year,
    expected_rows,
):

    raw = make_raw(year=year)

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert len(result) == expected_rows

    if expected_rows:

        assert result["year"].eq(year).all()


def test_custom_modern_floor(raw, cfg):

    cfg = replace(
        cfg,
        modern_floor_year=2027,
    )

    assert build_base_qualifying(
        raw,
        cfg,
    ).empty


def test_custom_ceiling(raw, cfg):

    cfg = replace(
        cfg,
        ceiling_year=2025,
    )

    assert build_base_qualifying(
        raw,
        cfg,
    ).empty


def test_unmatched_race_excluded(raw, cfg):

    raw.qualifying["raceId"] = 999

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert result.empty


# ==========================================================
# Qualifying time validity
# ==========================================================


@pytest.mark.parametrize(
    "value",
    [
        None,
        np.nan,
        "",
        " ",
        r"\N",
        "invalid",
        "39.999",
        "40.000",
        "0:40.000",
        "0",
        "-1",
        80.0,
    ],
)
def test_invalid_time_excluded(
    cfg,
    value,
):

    raw = make_raw(
        q2_count=0,
        q3_count=0,
    )

    raw.qualifying.loc[0, "q1"] = value

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert len(result) == 9

    assert 1 not in result["driverId"].values


@pytest.mark.parametrize(
    "value",
    [
        "40.001",
        "0:40.001",
        "80.000",
        "1:20.000",
        " 80.000 ",
    ],
)
def test_valid_time_retained(
    cfg,
    value,
):

    raw = make_raw(
        q2_count=0,
        q3_count=0,
    )

    raw.qualifying.loc[0, "q1"] = value

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert len(result) == 10

    assert 1 in result["driverId"].values


def test_equivalent_time_formats(raw, cfg):

    expected = build_base_qualifying(
        raw,
        cfg,
    )

    raw.qualifying.loc[0, "q1"] = "1:20.000"

    actual = build_base_qualifying(
        raw,
        cfg,
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )


# ==========================================================
# Independent session field restrictions
# ==========================================================


@pytest.mark.parametrize(
    "session,count,expected_count",
    [
        ("q1", 7, 0),
        ("q1", 8, 8),
        ("q1", 9, 9),
        ("q2", 4, 0),
        ("q2", 5, 5),
        ("q2", 6, 6),
        ("q3", 4, 0),
        ("q3", 5, 5),
        ("q3", 6, 6),
    ],
)
def test_minimum_session_field(
    cfg,
    session,
    count,
    expected_count,
):

    raw = make_raw(
        **{f"{session}_count": count}
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    actual_count = result["session"].eq(
        session
    ).sum()

    assert actual_count == expected_count


@pytest.mark.parametrize(
    "session",
    ["q1", "q2", "q3"],
)
def test_missing_session_column(
    raw,
    cfg,
    session,
):

    raw.qualifying = raw.qualifying.drop(
        columns=[session]
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert session not in result["session"].values

    assert set(result["session"]) == (
        set(QUALIFYING_SESSIONS) - {session}
    )


def test_missing_all_session_columns(
    raw,
    cfg,
):

    raw.qualifying = raw.qualifying.drop(
        columns=list(QUALIFYING_SESSIONS)
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert result.empty

    assert tuple(result.columns) == QUALIFYING_COLUMNS


def test_field_threshold_applied_after_time_filter(
    cfg,
):

    raw = make_raw(
        q1_count=8,
        q2_count=0,
        q3_count=0,
    )

    raw.qualifying.loc[0, "q1"] = "40.000"

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert result.empty


def test_session_acceptance_is_independent(cfg):

    raw = make_raw(
        q1_count=7,
        q2_count=5,
        q3_count=5,
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert result["session"].value_counts().to_dict() == {
        "q2": 5,
        "q3": 5,
    }


# ==========================================================
# Performance score construction
# ==========================================================


def test_faster_drivers_receive_higher_scores(
    raw,
    cfg,
):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    for _, group in result.groupby("session"):

        ordered = group.sort_values("driverId")

        assert np.all(
            np.diff(
                ordered["y_quali"].to_numpy()
            ) < 0.0
        )


def test_robust_standardisation_formula(cfg):

    raw = make_raw(
        n_drivers=8,
        q2_count=0,
        q3_count=0,
    )

    times = np.array(
        [
            80.0,
            80.1,
            80.3,
            80.5,
            80.8,
            81.0,
            81.3,
            81.5,
        ]
    )

    raw.qualifying["q1"] = [
        str(value)
        for value in times
    ]

    result = build_base_qualifying(
        raw,
        cfg,
    )

    raw_score = -(
        times - np.median(times)
    )

    mad = np.median(
        np.abs(
            raw_score - np.median(raw_score)
        )
    )

    scale = 1.4826 * mad

    expected = raw_score / scale

    expected = expected - expected.mean()

    expected = np.clip(
        expected,
        -4.0,
        4.0,
    )

    np.testing.assert_array_equal(
        result["y_quali"].to_numpy(),
        expected,
    )


def test_zero_mad_standard_deviation_fallback(
    cfg,
):

    raw = make_raw(
        n_drivers=8,
        q2_count=0,
        q3_count=0,
    )

    times = np.array(
        [80.0] * 7 + [81.0]
    )

    raw.qualifying["q1"] = [
        str(value)
        for value in times
    ]

    result = build_base_qualifying(
        raw,
        cfg,
    )

    scores = -(
        times - np.median(times)
    )

    expected = scores / np.std(
        scores,
        ddof=0,
    )

    expected -= expected.mean()

    expected = np.clip(
        expected,
        -4.0,
        4.0,
    )

    np.testing.assert_array_equal(
        result["y_quali"].to_numpy(),
        expected,
    )


def test_constant_session_scores_are_zero(
    raw,
    cfg,
):

    raw.qualifying["q1"] = "80.000"

    result = build_base_qualifying(
        raw,
        cfg,
    )

    q1 = result.loc[
        result["session"].eq("q1")
    ]

    assert q1["y_quali"].eq(0.0).all()


def test_unclipped_session_means_are_zero(
    raw,
    cfg,
):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    means = result.groupby(
        ["raceId", "session"]
    )["y_quali"].mean()

    np.testing.assert_allclose(
        means.to_numpy(),
        0.0,
        atol=1.0e-12,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "outlier",
    [41.0, 200.0],
)
def test_centring_precedes_clipping(
    cfg,
    outlier,
):

    raw = make_raw(
        n_drivers=10,
        q2_count=0,
        q3_count=0,
    )

    times = np.array(
        [
            80.0,
            80.1,
            80.2,
            80.3,
            80.4,
            80.5,
            80.6,
            80.7,
            80.8,
            outlier,
        ]
    )

    raw.qualifying["q1"] = [
        str(value)
        for value in times
    ]

    result = build_base_qualifying(
        raw,
        cfg,
    )

    scores = -(
        times - np.median(times)
    )

    scale = 1.4826 * np.median(
        np.abs(
            scores - np.median(scores)
        )
    )

    expected = scores / scale

    expected -= expected.mean()

    expected = np.clip(
        expected,
        -4.0,
        4.0,
    )

    np.testing.assert_array_equal(
        result["y_quali"].to_numpy(),
        expected,
    )

    assert result["y_quali"].between(
        -4.0,
        4.0,
    ).all()

    assert abs(
        result["y_quali"].mean()
    ) > 1.0e-6


def test_session_scores_are_independent(
    raw,
    cfg,
):

    original = build_base_qualifying(
        raw,
        cfg,
    )

    raw.qualifying.loc[0, "q3"] = "150.000"

    changed = build_base_qualifying(
        raw,
        cfg,
    )

    mask_original = original["session"].isin(
        ["q1", "q2"]
    )

    mask_changed = changed["session"].isin(
        ["q1", "q2"]
    )

    pd.testing.assert_frame_equal(
        original.loc[mask_original],
        changed.loc[mask_changed],
        check_exact=True,
    )

    assert not np.array_equal(
        original.loc[
            original["session"].eq("q3"),
            "y_quali",
        ].to_numpy(),
        changed.loc[
            changed["session"].eq("q3"),
            "y_quali",
        ].to_numpy(),
    )


# ==========================================================
# Qualifying observation weights
# ==========================================================


@pytest.mark.parametrize(
    "driver_id,expected_sessions,expected_weight",
    [
        (1, 3, 1.0 / 3.0),
        (5, 3, 1.0 / 3.0),
        (6, 2, 0.5),
        (7, 2, 0.5),
        (8, 1, 1.0),
        (10, 1, 1.0),
    ],
)
def test_inverse_session_count_weight(
    raw,
    cfg,
    driver_id,
    expected_sessions,
    expected_weight,
):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    driver = result.loc[
        result["driverId"].eq(driver_id)
    ]

    assert len(driver) == expected_sessions

    assert driver["quali_weight"].eq(
        expected_weight
    ).all()


def test_total_nominal_weight_is_one(
    raw,
    cfg,
):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    total = result.groupby(
        ["raceId", "driverId"]
    )["quali_weight"].sum()

    np.testing.assert_array_equal(
        total.to_numpy(),
        np.ones(len(total)),
    )


def test_weights_calculated_after_session_rejection(
    cfg,
):

    raw = make_raw(
        q2_count=4,
        q3_count=0,
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert len(result) == 10

    assert result["session"].eq("q1").all()

    assert result["quali_weight"].eq(1.0).all()


def test_weights_calculated_after_time_rejection(
    raw,
    cfg,
):

    raw.qualifying.loc[0, "q2"] = "40.000"

    result = build_base_qualifying(
        raw,
        cfg,
    )

    driver = result.loc[
        result["driverId"].eq(1)
    ]

    assert set(driver["session"]) == {
        "q1",
        "q3",
    }

    assert driver["quali_weight"].eq(0.5).all()


def test_weights_are_independent_across_races(
    raw,
    cfg,
):

    second = make_raw(
        race_id=200,
        q2_count=0,
        q3_count=0,
    )

    raw.races = pd.concat(
        [raw.races, second.races],
        ignore_index=True,
    )

    raw.qualifying = pd.concat(
        [
            raw.qualifying,
            second.qualifying,
        ],
        ignore_index=True,
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    driver = result.loc[
        result["driverId"].eq(1)
    ]

    assert driver.loc[
        driver["raceId"].eq(100),
        "quali_weight",
    ].eq(1.0 / 3.0).all()

    assert driver.loc[
        driver["raceId"].eq(200),
        "quali_weight",
    ].eq(1.0).all()


# ==========================================================
# Metadata and observation ordering
# ==========================================================


def test_driver_reference_mapping(raw, cfg):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    expected = result["driverId"].map(
        raw.driver_ref
    )

    pd.testing.assert_series_equal(
        result["driver"],
        expected.rename("driver"),
    )


def test_missing_driver_reference_fallback(
    raw,
    cfg,
):

    del raw.driver_ref[1]

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert result.loc[
        result["driverId"].eq(1),
        "driver",
    ].eq("1").all()


def test_constructor_metadata_preserved(
    raw,
    cfg,
):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    expected = raw.qualifying.set_index(
        "driverId"
    )["constructorId"]

    mapped = result["driverId"].map(
        expected
    )

    pd.testing.assert_series_equal(
        result["constructorId"],
        mapped.rename("constructorId"),
    )


def test_session_order_preserved(raw, cfg):

    result = build_base_qualifying(
        raw,
        cfg,
    )

    assert result["session"].tolist() == (
        ["q1"] * 10
        + ["q2"] * 7
        + ["q3"] * 5
    )


def test_source_order_preserved_within_session(
    raw,
    cfg,
):

    raw.qualifying = (
        raw.qualifying
        .iloc[::-1]
        .reset_index(drop=True)
    )

    result = build_base_qualifying(
        raw,
        cfg,
    )

    q1 = result.loc[
        result["session"].eq("q1")
    ]

    assert q1["driverId"].tolist() == list(
        range(10, 0, -1)
    )


def test_race_groups_sorted_by_race_id(cfg):

    first = make_raw(race_id=200)

    second = make_raw(race_id=100)

    first.races = pd.concat(
        [first.races, second.races],
        ignore_index=True,
    )

    first.qualifying = pd.concat(
        [
            first.qualifying,
            second.qualifying,
        ],
        ignore_index=True,
    )

    result = build_base_qualifying(
        first,
        cfg,
    )

    assert result["raceId"].tolist() == (
        [100] * 22
        + [200] * 22
    )


# ==========================================================
# Determinism and mutation protection
# ==========================================================


def test_base_repeat_build_determinism(
    raw,
    cfg,
):

    first = build_base_qualifying(
        raw,
        cfg,
    )

    second = build_base_qualifying(
        raw,
        cfg,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=True,
    )


def test_base_does_not_mutate_raw_inputs(
    raw,
    cfg,
):

    races_before = raw.races.copy(deep=True)

    qualifying_before = (
        raw.qualifying.copy(deep=True)
    )

    refs_before = raw.driver_ref.copy()

    build_base_qualifying(
        raw,
        cfg,
    )

    pd.testing.assert_frame_equal(
        raw.races,
        races_before,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        raw.qualifying,
        qualifying_before,
        check_exact=True,
    )

    assert raw.driver_ref == refs_before


# ==========================================================
# Complete qualifying builder
# ==========================================================


def test_complete_qualifying_schema(
    raw,
    cfg,
):

    result = build_timed_qualifying(
        raw,
        make_cov(raw),
        cfg,
    )

    assert result.shape == (22, 10)

    assert result.columns.tolist() == (
        list(QUALIFYING_COLUMNS)
        + ["tenure_raw", "tenure_c"]
    )


def test_complete_preserves_base_observations(
    raw,
    cfg,
):

    base = build_base_qualifying(
        raw,
        cfg,
    )

    complete = build_timed_qualifying(
        raw,
        make_cov(raw),
        cfg,
    )

    pd.testing.assert_frame_equal(
        complete[list(QUALIFYING_COLUMNS)],
        base,
        check_exact=True,
    )


def test_complete_attaches_canonical_familiarity(
    raw,
    cfg,
):

    cov = make_cov(raw)

    result = build_timed_qualifying(
        raw,
        cov,
        cfg,
    )

    expected = (
        result["driverId"].astype(float)
        / 20.0
    )

    np.testing.assert_array_equal(
        result["tenure_raw"].to_numpy(),
        expected.to_numpy(),
    )


def test_complete_centres_within_race_session(
    raw,
    cfg,
):

    result = build_timed_qualifying(
        raw,
        make_cov(raw),
        cfg,
    )

    expected = (
        result["tenure_raw"]
        - result.groupby(
            ["raceId", "session"]
        )["tenure_raw"].transform("mean")
    )

    np.testing.assert_array_equal(
        result["tenure_c"].to_numpy(),
        expected.to_numpy(),
    )

    means = result.groupby(
        ["raceId", "session"]
    )["tenure_c"].mean()

    np.testing.assert_allclose(
        means.to_numpy(),
        0.0,
        atol=1.0e-12,
        rtol=0.0,
    )


def test_complete_raw_familiarity_constant_across_sessions(
    raw,
    cfg,
):

    result = build_timed_qualifying(
        raw,
        make_cov(raw),
        cfg,
    )

    groups = result.groupby(
        ["raceId", "driverId"]
    )["tenure_raw"]

    spread = groups.max() - groups.min()

    assert spread.eq(0.0).all()


def test_complete_centred_familiarity_varies_by_session(
    raw,
    cfg,
):

    result = build_timed_qualifying(
        raw,
        make_cov(raw),
        cfg,
    )

    driver = result.loc[
        result["driverId"].eq(1)
    ]

    assert driver["tenure_raw"].nunique() == 1

    assert driver["tenure_c"].nunique() == 3


def test_complete_missing_familiarity_rejected(
    raw,
    cfg,
):

    cov = make_cov(raw)

    cov = cov.loc[
        cov["driverId"].ne(1)
    ]

    with pytest.raises(RuntimeError):

        build_timed_qualifying(
            raw,
            cov,
            cfg,
        )


def test_complete_duplicate_familiarity_rejected(
    raw,
    cfg,
):

    cov = make_cov(raw)

    cov = pd.concat(
        [cov, cov.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(pd.errors.MergeError):

        build_timed_qualifying(
            raw,
            cov,
            cfg,
        )


def test_complete_repeat_build_determinism(
    raw,
    cfg,
):

    cov = make_cov(raw)

    first = build_timed_qualifying(
        raw,
        cov,
        cfg,
    )

    second = build_timed_qualifying(
        raw,
        cov,
        cfg,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=True,
    )


def test_complete_does_not_mutate_inputs(
    raw,
    cfg,
):

    cov = make_cov(raw)

    cov_before = cov.copy(deep=True)

    qualifying_before = (
        raw.qualifying.copy(deep=True)
    )

    races_before = raw.races.copy(deep=True)

    refs_before = raw.driver_ref.copy()

    build_timed_qualifying(
        raw,
        cov,
        cfg,
    )

    pd.testing.assert_frame_equal(
        cov,
        cov_before,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        raw.qualifying,
        qualifying_before,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        raw.races,
        races_before,
        check_exact=True,
    )

    assert raw.driver_ref == refs_before
