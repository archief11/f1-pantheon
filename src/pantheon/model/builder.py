"""Construction of the joint Pantheon Bayesian model.

The model builder consumes explicitly prepared statistical inputs.
Data ingestion, feature construction, inference and persistence are
handled outside this module.
"""

import numpy as np
import pymc as pm
import pandas as pd
import scipy.sparse as sp
import pytensor.sparse as ps

from pantheon.config import Config
from pantheon.model.indexing import (
    IndexedObservations,
    StateIndex,
)
from pantheon.model.operators import ModelOperators

from pantheon.model.likelihoods import (
    student_t_contrast_mean,
    student_t_fixed_scale,
    student_t_level_mean,
    student_t_observation_scale,
    plackett_luce_logp_vectorized,
)


_POSITIVE_CONFIG_FIELDS = (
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


def _validate_config(cfg: Config) -> None:
    """Validate the distribution hyperparameters used by the builder."""

    if not isinstance(cfg, Config):
        raise TypeError("cfg must be a Config instance.")

    for name in _POSITIVE_CONFIG_FIELDS:

        value = getattr(cfg, name)

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            )
        ):
            raise ValueError(
                f"Config.{name} must be a numeric scalar."
            )

        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"Config.{name} must be finite and strictly positive."
            )


def _validate_state_index(index: StateIndex) -> None:
    """Validate state dimensions and deterministic index mappings."""

    if not isinstance(index, StateIndex):
        raise TypeError("index must be a StateIndex instance.")

    n_drivers = index.n_drivers
    n_dy = index.n_driver_years
    n_csy = index.n_constructor_years

    if n_drivers < 1:
        raise ValueError("StateIndex contains no drivers.")

    if n_dy < 1:
        raise ValueError("StateIndex contains no driver-season states.")

    if n_csy < 1:
        raise ValueError(
            "StateIndex contains no constructor-season states."
        )

    if n_dy < n_drivers:
        raise ValueError(
            "Driver-season count is smaller than driver count."
        )

    mappings = (
        (
            "d_map",
            index.unique_drivers,
            index.d_map,
        ),
        (
            "dy_map",
            index.active_driver_years,
            index.dy_map,
        ),
        (
            "csy_map",
            index.active_constructor_years,
            index.csy_map,
        ),
    )

    for name, keys, mapping in mappings:

        if len(set(keys)) != len(keys):
            raise ValueError(
                f"StateIndex.{name} contains duplicate state keys."
            )

        expected = {
            key: position
            for position, key in enumerate(keys)
        }

        if mapping != expected:
            raise ValueError(
                f"StateIndex.{name} disagrees with its state ordering."
            )

        for value in mapping.values():

            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
            ):
                raise ValueError(
                    f"StateIndex.{name} must contain integer indices."
                )

    dy_to_driver = index.dy_to_driver

    if not isinstance(dy_to_driver, np.ndarray):
        raise TypeError(
            "StateIndex.dy_to_driver must be a NumPy array."
        )

    if dy_to_driver.dtype != np.dtype(np.int64):
        raise ValueError(
            "StateIndex.dy_to_driver must use int64 indices."
        )

    if dy_to_driver.shape != (n_dy,):
        raise ValueError(
            "StateIndex.dy_to_driver has an inconsistent shape."
        )

    if np.any(dy_to_driver < 0) or np.any(
        dy_to_driver >= n_drivers
    ):
        raise ValueError(
            "StateIndex.dy_to_driver contains out-of-range indices."
        )

    expected_driver_mapping = []

    for driver, year in index.active_driver_years:

        if driver not in index.d_map:
            raise ValueError(
                f"Unknown driver in driver-season states: {driver!r}."
            )

        expected_driver_mapping.append(
            index.d_map[driver]
        )

    expected_driver_mapping = np.asarray(
        expected_driver_mapping,
        dtype=np.int64,
    )

    if not np.array_equal(
        dy_to_driver,
        expected_driver_mapping,
    ):
        raise ValueError(
            "StateIndex.dy_to_driver disagrees with driver-season keys."
        )

    if len(np.unique(dy_to_driver)) != n_drivers:
        raise ValueError(
            "StateIndex contains drivers without active season states."
        )


def _validate_operators(
    operators: ModelOperators,
    index: StateIndex,
) -> None:
    """Validate sparse operator storage and state-space dimensions."""

    if not isinstance(operators, ModelOperators):
        raise TypeError(
            "operators must be a ModelOperators instance."
        )

    n_dy = index.n_driver_years
    n_csy = index.n_constructor_years
    n_steps = index.n_driver_transitions

    expected_shapes = {
        "L_driver": (n_dy, n_steps),
        "P_driver": (n_dy, n_dy),
        "P_car": (n_csy, n_csy),
    }

    for name, expected_shape in expected_shapes.items():

        matrix = getattr(operators, name)

        if not sp.isspmatrix_csr(matrix):
            raise TypeError(
                f"ModelOperators.{name} must be a CSR matrix."
            )

        if matrix.dtype != np.dtype(np.float64):
            raise ValueError(
                f"ModelOperators.{name} must use float64 storage."
            )

        if matrix.shape != expected_shape:
            raise ValueError(
                f"ModelOperators.{name} has shape {matrix.shape}; "
                f"expected {expected_shape}."
            )

        if not np.all(np.isfinite(matrix.data)):
            raise ValueError(
                f"ModelOperators.{name} contains non-finite coefficients."
            )

        # SciPy's full format validation can modify sparse storage.
        # Validate an independent copy to preserve caller-owned inputs.
        try:
            matrix.copy().check_format(full_check=True)

        except ValueError as exc:
            raise ValueError(
                f"ModelOperators.{name} has invalid CSR storage."
            ) from exc


_MODERN_TABLE_SPECS = (
    ("pace_contrast", "tenure_diff", None),
    ("pace_level", "tenure_mean", None),
    ("q_contrast", "tenure_diff", ("q1", "q2", "q3")),
    ("q1_level", "tenure_mean", ("q1",)),
)


def _validate_integer_column(
    df: pd.DataFrame,
    column: str,
    *,
    label: str,
) -> np.ndarray:
    """Validate an integer-valued observation column without coercion."""

    series = df[column]

    if series.isna().any():
        raise ValueError(
            f"{label}.{column} contains missing values."
        )

    values = series.to_numpy()

    if values.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"{label}.{column} must use integer storage."
        )

    return values


def _validate_numeric_column(
    df: pd.DataFrame,
    column: str,
    *,
    label: str,
) -> np.ndarray:
    """Validate a finite real-valued observation column."""

    series = df[column]

    if series.isna().any():
        raise ValueError(
            f"{label}.{column} contains missing values."
        )

    values = series.to_numpy()

    if values.dtype.kind not in ("i", "u", "f"):
        raise ValueError(
            f"{label}.{column} must contain real numeric values."
        )

    with np.errstate(over="ignore", invalid="ignore"):

        values = values.astype(
            np.float64,
            copy=False,
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{label}.{column} contains non-finite values."
        )

    return values


def _validate_modern_table(
    df: pd.DataFrame,
    index: StateIndex,
    *,
    cfg: Config,
    label: str,
    tenure_column: str,
    allowed_sessions: tuple[str, ...] | None,
) -> None:
    """Validate one indexed modern likelihood input table."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"{label} must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            f"{label} contains no observations."
        )

    if not df.columns.is_unique:
        raise ValueError(
            f"{label} contains duplicate column names."
        )

    required_columns = {
        "raceId",
        "year",
        "constructorId",
        "driver_a",
        "driver_b",
        "driverId_a",
        "driverId_b",
        "dy_a",
        "dy_b",
        "csy",
        "y",
        "weight",
        tenure_column,
    }

    if allowed_sessions is not None:

        required_columns.add("session")

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{label} is missing required columns: "
            f"{sorted(missing_columns)}."
        )

    # Validate numerical inputs before any symbolic conversion.

    _validate_numeric_column(
        df,
        "y",
        label=label,
    )

    _validate_numeric_column(
        df,
        tenure_column,
        label=label,
    )

    weights = _validate_numeric_column(
        df,
        "weight",
        label=label,
    )

    if np.any(weights <= 0):
        raise ValueError(
            f"{label}.weight must be strictly positive."
        )

    # Preserve the original inverse square-root scale convention.
    # This check does not alter the supplied weights.

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):

        fixed_scale = 1.0 / np.sqrt(weights)

    if (
        not np.all(np.isfinite(fixed_scale))
        or np.any(fixed_scale <= 0)
    ):
        raise ValueError(
            f"{label}.weight produces invalid observation scales."
        )

    # Validate integer metadata and state indices.

    integer_columns = {}

    for column in (
        "raceId",
        "year",
        "constructorId",
        "driverId_a",
        "driverId_b",
        "dy_a",
        "dy_b",
        "csy",
    ):

        integer_columns[column] = (
            _validate_integer_column(
                df,
                column,
                label=label,
            )
        )

    years = integer_columns["year"]

    if (
        np.any(years < cfg.modern_floor_year)
        or np.any(years > cfg.ceiling_year)
    ):
        raise ValueError(
            f"{label}.year is outside configured modern coverage."
        )

    for column in (
        "raceId",
        "constructorId",
        "driverId_a",
        "driverId_b",
    ):

        if np.any(integer_columns[column] <= 0):
            raise ValueError(
                f"{label}.{column} must contain positive identifiers."
            )

    for column, upper_bound in (
        ("dy_a", index.n_driver_years),
        ("dy_b", index.n_driver_years),
        ("csy", index.n_constructor_years),
    ):

        values = integer_columns[column]

        if (
            np.any(values < 0)
            or np.any(values >= upper_bound)
        ):
            raise ValueError(
                f"{label}.{column} contains out-of-range state indices."
            )

    dy_a = integer_columns["dy_a"]
    dy_b = integer_columns["dy_b"]
    csy = integer_columns["csy"]

    if np.any(dy_a == dy_b):
        raise ValueError(
            f"{label} contains identical teammate state indices."
        )

    if np.any(
        integer_columns["driverId_a"]
        == integer_columns["driverId_b"]
    ):
        raise ValueError(
            f"{label} contains identical teammate driver identifiers."
        )

    if np.any(
        index.dy_to_driver[dy_a]
        == index.dy_to_driver[dy_b]
    ):
        raise ValueError(
            f"{label} contains repeated teammate identities."
        )

    # Recover driver-season and constructor-season metadata
    # directly from the accepted state ordering.

    state_drivers = np.asarray(
        [
            driver
            for driver, year in index.active_driver_years
        ],
        dtype=object,
    )

    state_driver_years = np.asarray(
        [
            year
            for driver, year in index.active_driver_years
        ],
        dtype=np.int64,
    )

    state_constructors = np.asarray(
        [
            constructor
            for constructor, year
            in index.active_constructor_years
        ],
        dtype=np.int64,
    )

    state_constructor_years = np.asarray(
        [
            year
            for constructor, year
            in index.active_constructor_years
        ],
        dtype=np.int64,
    )

    for column, state_indices in (
        ("driver_a", dy_a),
        ("driver_b", dy_b),
    ):

        series = df[column]

        if series.isna().any():
            raise ValueError(
                f"{label}.{column} contains missing identities."
            )

        identities = series.to_numpy()

        if not all(
            isinstance(value, str) and bool(value.strip())
            for value in identities
        ):
            raise ValueError(
                f"{label}.{column} contains invalid driver identities."
            )

        if not np.array_equal(
            identities,
            state_drivers[state_indices],
        ):
            raise ValueError(
                f"{label}.{column} disagrees with indexed driver states."
            )

        if not np.array_equal(
            years,
            state_driver_years[state_indices],
        ):
            raise ValueError(
                f"{label}.{column} disagrees with indexed driver seasons."
            )

    if not np.array_equal(
        integer_columns["constructorId"],
        state_constructors[csy],
    ):
        raise ValueError(
            f"{label}.constructorId disagrees with indexed constructors."
        )

    if not np.array_equal(
        years,
        state_constructor_years[csy],
    ):
        raise ValueError(
            f"{label}.year disagrees with indexed constructor seasons."
        )

    # Qualifying session semantics.

    if allowed_sessions is not None:

        sessions = df["session"]

        if not sessions.isin(allowed_sessions).all():
            raise ValueError(
                f"{label}.session contains invalid session labels; "
                f"expected {allowed_sessions}."
            )

    # Use unordered teammate state pairs to detect duplicated
    # observations, including accidentally reversed pairings.

    duplicate_keys = pd.DataFrame(
        {
            "raceId": integer_columns["raceId"],
            "year": years,
            "constructorId": integer_columns["constructorId"],
            "dy_low": np.minimum(dy_a, dy_b),
            "dy_high": np.maximum(dy_a, dy_b),
        }
    )

    if allowed_sessions is not None:

        duplicate_keys["session"] = (
            df["session"].to_numpy()
        )

    if duplicate_keys.duplicated().any():
        raise ValueError(
            f"{label} contains duplicate observation pair keys."
        )


def _validate_modern_observations(
    observations: IndexedObservations,
    index: StateIndex,
    *,
    cfg: Config,
) -> None:
    """Validate all four modern likelihood input tables."""

    if not isinstance(
        observations,
        IndexedObservations,
    ):
        raise TypeError(
            "observations must be an IndexedObservations instance."
        )

    for label, tenure_column, allowed_sessions in (
        _MODERN_TABLE_SPECS
    ):

        _validate_modern_table(
            getattr(observations, label),
            index,
            cfg=cfg,
            label=label,
            tenure_column=tenure_column,
            allowed_sessions=allowed_sessions,
        )


_HISTORICAL_PACK_KEYS = (
    "dy",
    "csy",
    "tenure",
    "valid",
    "choice",
    "candidate_mask",
    "raceId",
    "year",
    "n_races",
    "max_field",
)


def _validate_historical_table(
    df: pd.DataFrame,
    index: StateIndex,
    *,
    cfg: Config,
    label: str,
) -> None:
    """Validate an indexed historical ranking source table."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"{label} must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            f"{label} contains no ranking observations."
        )

    if not df.columns.is_unique:
        raise ValueError(
            f"{label} contains duplicate column names."
        )

    required_columns = {
        "raceId",
        "year",
        "driverId",
        "driver",
        "constructorId",
        "rank_value",
        "tenure_c",
        "dy",
        "csy",
    }

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{label} is missing required columns: "
            f"{sorted(missing_columns)}."
        )

    # Validate ranking values and familiarity.

    ranks = _validate_numeric_column(
        df,
        "rank_value",
        label=label,
    )

    if np.any(ranks <= 0):
        raise ValueError(
            f"{label}.rank_value must be strictly positive."
        )

    _validate_numeric_column(
        df,
        "tenure_c",
        label=label,
    )

    # Validate integer identifiers and model state indices.

    integer_columns = {}

    for column in (
        "raceId",
        "year",
        "driverId",
        "constructorId",
        "dy",
        "csy",
    ):

        integer_columns[column] = (
            _validate_integer_column(
                df,
                column,
                label=label,
            )
        )

    for column in (
        "raceId",
        "driverId",
        "constructorId",
    ):

        if np.any(integer_columns[column] <= 0):
            raise ValueError(
                f"{label}.{column} must contain positive identifiers."
            )

    years = integer_columns["year"]

    if (
        np.any(years < cfg.historical_floor_year)
        or np.any(years > cfg.historical_ceiling_year)
    ):
        raise ValueError(
            f"{label}.year is outside configured historical coverage."
        )

    for column, upper_bound in (
        ("dy", index.n_driver_years),
        ("csy", index.n_constructor_years),
    ):

        values = integer_columns[column]

        if (
            np.any(values < 0)
            or np.any(values >= upper_bound)
        ):
            raise ValueError(
                f"{label}.{column} contains out-of-range state indices."
            )

    dy = integer_columns["dy"]
    csy = integer_columns["csy"]

    # Validate driver identity metadata.

    driver_series = df["driver"]

    if driver_series.isna().any():
        raise ValueError(
            f"{label}.driver contains missing identities."
        )

    driver_identities = driver_series.to_numpy()

    if not all(
        isinstance(value, str) and bool(value.strip())
        for value in driver_identities
    ):
        raise ValueError(
            f"{label}.driver contains invalid driver identities."
        )

    # Recover metadata from the accepted state ordering.

    state_drivers = np.asarray(
        [
            driver
            for driver, year in index.active_driver_years
        ],
        dtype=object,
    )

    state_driver_years = np.asarray(
        [
            year
            for driver, year in index.active_driver_years
        ],
        dtype=np.int64,
    )

    state_constructors = np.asarray(
        [
            constructor
            for constructor, year
            in index.active_constructor_years
        ],
        dtype=np.int64,
    )

    state_constructor_years = np.asarray(
        [
            year
            for constructor, year
            in index.active_constructor_years
        ],
        dtype=np.int64,
    )

    if not np.array_equal(
        driver_identities,
        state_drivers[dy],
    ):
        raise ValueError(
            f"{label}.driver disagrees with indexed driver states."
        )

    if not np.array_equal(
        years,
        state_driver_years[dy],
    ):
        raise ValueError(
            f"{label}.year disagrees with indexed driver seasons."
        )

    if not np.array_equal(
        integer_columns["constructorId"],
        state_constructors[csy],
    ):
        raise ValueError(
            f"{label}.constructorId disagrees with indexed constructors."
        )

    if not np.array_equal(
        years,
        state_constructor_years[csy],
    ):
        raise ValueError(
            f"{label}.year disagrees with indexed constructor seasons."
        )

    # Each race must contain a single season and at least
    # two distinct participating drivers.

    race_groups = df.groupby(
        "raceId",
        sort=True,
    )

    if not (
        race_groups["year"].nunique() == 1
    ).all():
        raise ValueError(
            f"{label} contains races spanning multiple seasons."
        )

    if (race_groups.size() < 2).any():
        raise ValueError(
            f"{label} contains rankings with fewer than two drivers."
        )

    if df.duplicated(
        subset=["raceId", "driverId"]
    ).any():
        raise ValueError(
            f"{label} contains duplicate race-driver identifiers."
        )

    if df.duplicated(
        subset=["raceId", "dy"]
    ).any():
        raise ValueError(
            f"{label} contains duplicate race-driver states."
        )

    # Tied rank values and gaps between ranks are permitted.
    # Their original sequential ordering is handled by packing.


def _validate_historical_pack(
    packed: dict[str, np.ndarray | int],
    index: StateIndex,
    *,
    cfg: Config,
    label: str,
) -> None:
    """Validate the internal structure of a historical ranking pack."""

    if not isinstance(packed, dict):
        raise TypeError(
            f"{label} must be a ranking pack dictionary."
        )

    expected_keys = set(_HISTORICAL_PACK_KEYS)

    actual_keys = set(packed)

    if actual_keys != expected_keys:

        missing = expected_keys - actual_keys
        unexpected = actual_keys - expected_keys

        raise ValueError(
            f"{label} has an invalid key inventory; "
            f"missing={sorted(missing, key=str)}, "
            f"unexpected={sorted(unexpected, key=str)}."
        )

    # Validate scalar dimensions without coercing them.

    for key in (
        "n_races",
        "max_field",
    ):

        value = packed[key]

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
        ):
            raise TypeError(
                f"{label}.{key} must be an integer scalar."
            )

    n_races = packed["n_races"]
    max_field = packed["max_field"]

    if n_races < 1:
        raise ValueError(
            f"{label}.n_races must be strictly positive."
        )

    if max_field < 2:
        raise ValueError(
            f"{label}.max_field must be at least two."
        )

    matrix_shape = (
        n_races,
        max_field,
    )

    array_specs = {
        "dy": (
            matrix_shape,
            np.dtype(np.int64),
        ),

        "csy": (
            matrix_shape,
            np.dtype(np.int64),
        ),

        "tenure": (
            matrix_shape,
            np.dtype(np.float64),
        ),

        "valid": (
            matrix_shape,
            np.dtype(np.bool_),
        ),

        "choice": (
            matrix_shape,
            np.dtype(np.bool_),
        ),

        "candidate_mask": (
            (max_field, max_field),
            np.dtype(np.bool_),
        ),

        "raceId": (
            (n_races,),
            np.dtype(np.int64),
        ),

        "year": (
            (n_races,),
            np.dtype(np.int64),
        ),
    }

    for key, (expected_shape, expected_dtype) in (
        array_specs.items()
    ):

        values = packed[key]

        if not isinstance(values, np.ndarray):
            raise TypeError(
                f"{label}.{key} must be a NumPy array."
            )

        if values.shape != expected_shape:
            raise ValueError(
                f"{label}.{key} has shape {values.shape}; "
                f"expected {expected_shape}."
            )

        if values.dtype != expected_dtype:
            raise ValueError(
                f"{label}.{key} must use {expected_dtype} storage."
            )

    # Bounds apply to all state indices, including padding.
    # The likelihood performs indexing before applying masks.

    for key, upper_bound in (
        ("dy", index.n_driver_years),
        ("csy", index.n_constructor_years),
    ):

        values = packed[key]

        if (
            np.any(values < 0)
            or np.any(values >= upper_bound)
        ):
            raise ValueError(
                f"{label}.{key} contains out-of-range state indices."
            )

    if not np.all(
        np.isfinite(packed["tenure"])
    ):
        raise ValueError(
            f"{label}.tenure contains non-finite values."
        )

    # Race metadata must follow the original sorted grouping.

    race_ids = packed["raceId"]

    if np.any(race_ids <= 0):
        raise ValueError(
            f"{label}.raceId must contain positive identifiers."
        )

    if np.any(
        race_ids[1:] <= race_ids[:-1]
    ):
        raise ValueError(
            f"{label}.raceId must be strictly increasing."
        )

    years = packed["year"]

    if (
        np.any(years < cfg.historical_floor_year)
        or np.any(years > cfg.historical_ceiling_year)
    ):
        raise ValueError(
            f"{label}.year is outside configured historical coverage."
        )

    # Validate the left-aligned ranking masks.

    valid = packed["valid"]
    choice = packed["choice"]

    field_sizes = valid.sum(axis=1)

    if np.any(field_sizes < 2):
        raise ValueError(
            f"{label} contains rankings with fewer than two drivers."
        )

    if field_sizes.max() != max_field:
        raise ValueError(
            f"{label}.max_field disagrees with the largest ranking."
        )

    positions = np.arange(
        max_field,
        dtype=np.int64,
    )[None, :]

    expected_valid = (
        positions < field_sizes[:, None]
    )

    if not np.array_equal(
        valid,
        expected_valid,
    ):
        raise ValueError(
            f"{label}.valid must contain left-aligned ranking entries."
        )

    expected_choice = (
        positions < (field_sizes[:, None] - 1)
    )

    if not np.array_equal(
        choice,
        expected_choice,
    ):
        raise ValueError(
            f"{label}.choice must select the first n-1 valid entries."
        )

    # Preserve the canonical padding emitted by pack_rankings.

    for key in (
        "dy",
        "csy",
        "tenure",
    ):

        if np.any(
            packed[key][~valid] != 0
        ):
            raise ValueError(
                f"{label}.{key} must contain zero-valued padding."
            )

    # The candidate mask must include the current position
    # and every subsequent position, before applying valid.

    expected_candidate_mask = np.triu(
        np.ones(
            (max_field, max_field),
            dtype=bool,
        )
    )

    if not np.array_equal(
        packed["candidate_mask"],
        expected_candidate_mask,
    ):
        raise ValueError(
            f"{label}.candidate_mask must be exactly upper triangular."
        )

    # Check season alignment for valid ranking positions only.
    # Padding state zero need not belong to the ranking season.

    state_driver_years = np.asarray(
        [
            year
            for driver, year in index.active_driver_years
        ],
        dtype=np.int64,
    )

    state_constructor_years = np.asarray(
        [
            year
            for constructor, year in index.active_constructor_years
        ],
        dtype=np.int64,
    )

    expected_years = np.broadcast_to(
        years[:, None],
        matrix_shape,
    )[valid]

    if not np.array_equal(
        state_driver_years[packed["dy"][valid]],
        expected_years,
    ):
        raise ValueError(
            f"{label}.dy disagrees with packed ranking seasons."
        )

    if not np.array_equal(
        state_constructor_years[packed["csy"][valid]],
        expected_years,
    ):
        raise ValueError(
            f"{label}.csy disagrees with packed ranking seasons."
        )

    # A driver may appear only once within a ranking.

    for race_position, field_size in enumerate(
        field_sizes
    ):

        driver_states = packed["dy"][
            race_position,
            :field_size,
        ]

        driver_indices = (
            index.dy_to_driver[driver_states]
        )

        if (
            np.unique(driver_indices).size
            != field_size
        ):
            raise ValueError(
                f"{label} contains repeated driver identities "
                f"in raceId={race_ids[race_position]}."
            )


def _validate_historical_pack_correspondence(
    df: pd.DataFrame,
    packed: dict[str, np.ndarray | int],
    *,
    label: str,
) -> None:
    """Verify exact correspondence with the indexed ranking source."""

    # This function assumes the source table and pack have
    # already passed their individual structural validators.

    race_groups = df.groupby(
        "raceId",
        sort=True,
    )

    if race_groups.ngroups != packed["n_races"]:
        raise ValueError(
            f"{label} race count disagrees with its source table."
        )

    for race_position, (race_id, group) in enumerate(
        race_groups
    ):

        # Preserve the original pack_rankings sorting convention.
        # In particular, do not introduce a stable sort or a
        # secondary tie-breaking key.

        ordered = group.sort_values(
            "rank_value"
        )

        field_size = len(ordered)

        if packed["raceId"][race_position] != race_id:
            raise ValueError(
                f"{label}.raceId disagrees with source race ordering."
            )

        if (
            packed["year"][race_position]
            != ordered["year"].iloc[0]
        ):
            raise ValueError(
                f"{label}.year disagrees with its source table "
                f"for raceId={race_id}."
            )

        if (
            packed["valid"][race_position].sum()
            != field_size
        ):
            raise ValueError(
                f"{label} field size disagrees with its source table "
                f"for raceId={race_id}."
            )

        for pack_key, source_column, dtype in (
            ("dy", "dy", np.int64),
            ("csy", "csy", np.int64),
            ("tenure", "tenure_c", np.float64),
        ):

            expected = ordered[source_column].to_numpy(
                dtype=dtype,
            )

            actual = packed[pack_key][
                race_position,
                :field_size,
            ]

            if not np.array_equal(
                actual,
                expected,
            ):
                raise ValueError(
                    f"{label}.{pack_key} disagrees with source "
                    f"ranking order or values for raceId={race_id}."
                )


def _validate_historical_observations(
    observations: IndexedObservations,
    index: StateIndex,
    hist_q_pack: dict[str, np.ndarray | int],
    hist_race_pack: dict[str, np.ndarray | int],
    *,
    cfg: Config,
) -> None:
    """Validate both historical likelihood inputs."""

    if not isinstance(
        observations,
        IndexedObservations,
    ):
        raise TypeError(
            "observations must be an IndexedObservations instance."
        )

    for table_label, pack_label, packed in (
        (
            "hist_quali",
            "hist_q_pack",
            hist_q_pack,
        ),

        (
            "hist_race",
            "hist_race_pack",
            hist_race_pack,
        ),
    ):

        df = getattr(
            observations,
            table_label,
        )

        _validate_historical_table(
            df,
            index,
            cfg=cfg,
            label=table_label,
        )

        _validate_historical_pack(
            packed,
            index,
            cfg=cfg,
            label=pack_label,
        )

        _validate_historical_pack_correspondence(
            df,
            packed,
            label=pack_label,
        )


def validate_model_inputs(
    observations: IndexedObservations,
    index: StateIndex,
    operators: ModelOperators,
    hist_q_pack: dict[str, np.ndarray | int],
    hist_race_pack: dict[str, np.ndarray | int],
    *,
    cfg: Config,
) -> None:
    """Validate all inputs required by the joint statistical model.

    Validation is performed before statistical graph construction.
    The configuration, state index, sparse operators, modern
    observations and historical rankings are checked in dependency
    order.

    Parameters
    ----------
    observations
        Indexed modern observations and historical ranking tables.
    index
        Driver, driver-season and constructor-season state index.
    operators
        Sparse driver drift and weighted centring operators.
    hist_q_pack
        Packed historical qualifying rankings.
    hist_race_pack
        Packed historical race rankings.
    cfg
        Explicit model configuration.

    Returns
    -------
    None
        Successful validation does not produce or modify model inputs.

    Raises
    ------
    TypeError
        If an input violates its required type or storage contract.
    ValueError
        If an input violates structural, numerical or semantic
        validation requirements.

    Notes
    -----
    Validation is fail-fast. Exceptions raised by individual
    validators propagate without interception.

    This function does not construct a statistical model, import a
    statistical backend directly, compile a graph, perform inference
    or write model outputs.
    """

    _validate_config(cfg)

    _validate_state_index(index)

    _validate_operators(
        operators,
        index,
    )

    _validate_modern_observations(
        observations,
        index,
        cfg=cfg,
    )

    _validate_historical_observations(
        observations,
        index,
        hist_q_pack,
        hist_race_pack,
        cfg=cfg,
    )


def sparse_matvec(
    A,
    x,
):
    """Multiply a sparse matrix by a symbolic vector.

    This helper is compatible with the PyTensor/JAX compilation
    path and is used to construct the symbolic driver drift and
    weighted centring operations.

    Parameters
    ----------
    A
        Prepared sparse matrix.
    x
        Compatible symbolic vector.

    Returns
    -------
    Symbolic vector
        Matrix-vector product.
    """

    return ps.structured_dot(
        A,
        x[:, None],
    )[:, 0]


def _build_driver_latent_states(
    theta_z,
    drift_z,
    sigma_driver_base,
    sigma_driver_drift,
    index: StateIndex,
    operators: ModelOperators,
):
    """
    Construct centred symbolic driver-season abilities.

    Scale parameters are supplied on their constrained scale.
    The state index and operators must already be validated.
    This helper does not register PyMC variables.
    """

    L_driver_pt = ps.as_sparse_variable(
        operators.L_driver
    )

    P_driver_pt = ps.as_sparse_variable(
        operators.P_driver
    )

    theta_raw_dy = (
        sigma_driver_base
        * theta_z[index.dy_to_driver]
    )

    raw_alpha = (
        theta_raw_dy
        + sparse_matvec(
            L_driver_pt,
            sigma_driver_drift * drift_z,
        )
    )

    alpha_dy = sparse_matvec(
        P_driver_pt,
        raw_alpha,
    )

    return alpha_dy


def _build_constructor_latent_states(
    car_z,
    sigma_car,
    operators: ModelOperators,
):
    """
    Construct centred symbolic constructor-season abilities.

    The scale parameter is supplied on its constrained scale.
    The operators must already be validated.
    This helper does not register PyMC variables.
    """

    P_car_pt = ps.as_sparse_variable(
        operators.P_car
    )

    car_csy = sparse_matvec(
        P_car_pt,
        sigma_car * car_z,
    )

    return car_csy


def _build_latent_states(
    theta_z,
    drift_z,
    car_z,
    sigma_driver_base,
    sigma_driver_drift,
    sigma_car,
    index: StateIndex,
    operators: ModelOperators,
):
    """
    Construct centred symbolic driver and constructor abilities.

    Retain the combined latent-state interface while delegating
    to independent driver and constructor mathematical helpers.

    Scale parameters are supplied on their constrained scale.
    State indices and operators must already be validated.

    Returns
    -------
    alpha_dy
        Symbolic centred driver-season abilities.
    car_csy
        Symbolic centred constructor-season abilities.
    """

    alpha_dy = _build_driver_latent_states(
        theta_z,
        drift_z,
        sigma_driver_base,
        sigma_driver_drift,
        index,
        operators,
    )

    car_csy = _build_constructor_latent_states(
        car_z,
        sigma_car,
        operators,
    )

    return alpha_dy, car_csy


def _build_driver_priors(
    index: StateIndex,
    operators: ModelOperators,
    *,
    cfg: Config,
):
    """Declare the original driver baseline and drift priors.

    Requires an active PyMC model context and prevalidated
    structural inputs and configuration.

    Returns the four random variables in their original
    declaration order.
    """

    n_drivers = len(index.unique_drivers)
    n_steps = operators.L_driver.shape[1]

    sigma_driver_base = pm.HalfNormal(
        'sigma_driver_base',
        sigma=cfg.sigma_driver_base_prior,
    )

    theta_z = pm.Normal(
        'theta_z',
        mu=0.0,
        sigma=1.0,
        shape=n_drivers,
    )

    sigma_driver_drift = pm.HalfNormal(
        'sigma_driver_drift',
        sigma=cfg.sigma_driver_drift_prior,
    )

    drift_z = pm.Normal(
        'drift_z',
        mu=0.0,
        sigma=1.0,
        shape=n_steps,
    )

    return (
        sigma_driver_base,
        theta_z,
        sigma_driver_drift,
        drift_z,
    )


def _build_constructor_priors(
    index: StateIndex,
    *,
    cfg: Config,
):
    """Declare the original constructor ability priors.

    Requires an active PyMC model context and a prevalidated
    state index and configuration.

    Returns the two random variables in their original
    declaration order.
    """

    n_csy = len(index.active_constructor_years)

    sigma_car = pm.HalfNormal(
        'sigma_car',
        sigma=cfg.sigma_car_prior,
    )

    car_z = pm.Normal(
        'car_z',
        mu=0.0,
        sigma=1.0,
        shape=n_csy,
    )

    return (
        sigma_car,
        car_z,
    )


def _build_likelihood_priors(
    *,
    cfg: Config,
):
    """Declare familiarity, observation-scale and temperature priors.

    Requires an active PyMC model context and prevalidated
    configuration.

    Returns the seven random variables in their original
    declaration order.
    """

    gamma_tenure = pm.HalfNormal(
        'gamma_tenure',
        sigma=cfg.gamma_tenure_sigma,
    )

    sigma_pace_contrast = pm.HalfNormal(
        'sigma_pace_contrast',
        sigma=cfg.obs_sigma_prior,
    )

    sigma_pace_level = pm.HalfNormal(
        'sigma_pace_level',
        sigma=cfg.obs_sigma_prior,
    )

    sigma_q_contrast = pm.HalfNormal(
        'sigma_q_contrast',
        sigma=cfg.obs_sigma_prior,
    )

    sigma_q_level = pm.HalfNormal(
        'sigma_q_level',
        sigma=cfg.obs_sigma_prior,
    )

    tau_hist_quali = pm.LogNormal(
        'tau_hist_quali',
        mu=np.log(cfg.hist_quali_tau_median),
        sigma=cfg.hist_tau_log_sigma,
    )

    tau_hist_race = pm.LogNormal(
        'tau_hist_race',
        mu=np.log(cfg.hist_race_tau_median),
        sigma=cfg.hist_tau_log_sigma,
    )

    return (
        gamma_tenure,
        sigma_pace_contrast,
        sigma_pace_level,
        sigma_q_contrast,
        sigma_q_level,
        tau_hist_quali,
        tau_hist_race,
    )


def _build_student_t_contrast(
    name: str,
    df: pd.DataFrame,
    alpha_dy,
    gamma_tenure,
    sigma,
    *,
    cfg: Config,
):
    """Register a Student-t teammate contrast likelihood.

    The caller must provide validated, indexed observations and
    an active PyMC model context.
    """
    fixed_scale = student_t_fixed_scale(
        df["weight"].to_numpy(dtype=float)
    )

    dy_a = df["dy_a"].to_numpy(dtype=np.int64)
    dy_b = df["dy_b"].to_numpy(dtype=np.int64)

    tenure_diff = df["tenure_diff"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    mu = student_t_contrast_mean(
        alpha_dy,
        dy_a,
        dy_b,
        gamma_tenure,
        tenure_diff,
    )

    return pm.StudentT(
        name,
        nu=cfg.student_t_nu,
        mu=mu,
        sigma=student_t_observation_scale(
            sigma,
            fixed_scale,
        ),
        observed=y,
    )


def _build_student_t_level(
    name: str,
    df: pd.DataFrame,
    alpha_dy,
    car_csy,
    gamma_tenure,
    sigma,
    *,
    cfg: Config,
):
    """Register a Student-t teammate level likelihood.

    The caller must provide validated, indexed observations and
    an active PyMC model context.
    """
    fixed_scale = student_t_fixed_scale(
        df["weight"].to_numpy(dtype=float)
    )

    dy_a = df["dy_a"].to_numpy(dtype=np.int64)
    dy_b = df["dy_b"].to_numpy(dtype=np.int64)
    csy = df["csy"].to_numpy(dtype=np.int64)

    tenure_mean = df["tenure_mean"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    mu = student_t_level_mean(
        alpha_dy,
        car_csy,
        dy_a,
        dy_b,
        csy,
        gamma_tenure,
        tenure_mean,
    )

    return pm.StudentT(
        name,
        nu=cfg.student_t_nu,
        mu=mu,
        sigma=student_t_observation_scale(
            sigma,
            fixed_scale,
        ),
        observed=y,
    )


def _build_modern_likelihoods(
    observations: IndexedObservations,
    alpha_dy,
    car_csy,
    gamma_tenure,
    sigma_pace_contrast,
    sigma_pace_level,
    sigma_q_contrast,
    sigma_q_level,
    *,
    cfg: Config,
):
    """Register the four modern Student-t likelihood components.

    Preserve the original notebook declaration order and the
    qualifying Q1-only level observation policy.
    """
    like_pace_contrast = _build_student_t_contrast(
        "like_pace_contrast",
        observations.pace_contrast,
        alpha_dy,
        gamma_tenure,
        sigma_pace_contrast,
        cfg=cfg,
    )

    like_pace_level = _build_student_t_level(
        "like_pace_level",
        observations.pace_level,
        alpha_dy,
        car_csy,
        gamma_tenure,
        sigma_pace_level,
        cfg=cfg,
    )

    like_q_contrast = _build_student_t_contrast(
        "like_q_contrast",
        observations.q_contrast,
        alpha_dy,
        gamma_tenure,
        sigma_q_contrast,
        cfg=cfg,
    )

    like_q_level = _build_student_t_level(
        "like_q_level",
        observations.q1_level,
        alpha_dy,
        car_csy,
        gamma_tenure,
        sigma_q_level,
        cfg=cfg,
    )

    return (
        like_pace_contrast,
        like_pace_level,
        like_q_contrast,
        like_q_level,
    )


def _build_historical_likelihoods(
    hist_q_pack: dict[str, np.ndarray | int],
    hist_race_pack: dict[str, np.ndarray | int],
    alpha_dy,
    car_csy,
    gamma_tenure,
    tau_hist_quali,
    tau_hist_race,
):
    """
    Register the historical qualifying and race likelihood potentials.

    The caller owns the active PyMC model context and is responsible
    for validating the ranking packs before construction.
    """
    hist_q_logp = plackett_luce_logp_vectorized(
        hist_q_pack,
        alpha_dy,
        car_csy,
        gamma_tenure,
        tau_hist_quali,
    )

    like_hist_quali = pm.Potential(
        "like_hist_quali",
        hist_q_logp,
    )

    hist_race_logp = plackett_luce_logp_vectorized(
        hist_race_pack,
        alpha_dy,
        car_csy,
        gamma_tenure,
        tau_hist_race,
    )

    like_hist_race = pm.Potential(
        "like_hist_race",
        hist_race_logp,
    )

    return like_hist_quali, like_hist_race


def build_joint_model(
    observations: IndexedObservations,
    index: StateIndex,
    operators: ModelOperators,
    hist_q_pack: dict[str, np.ndarray | int],
    hist_race_pack: dict[str, np.ndarray | int],
    *,
    cfg: Config,
) -> pm.Model:
    """Construct the joint Pantheon Bayesian model.

    All statistical inputs must be prepared before calling this
    function. Input validation is completed before entering the
    PyMC model context.

    Parameters
    ----------
    observations
        Indexed modern observations and historical ranking tables.
    index
        Driver, driver-season and constructor-season state index.
    operators
        Sparse driver drift and weighted centring operators.
    hist_q_pack
        Packed historical qualifying rankings.
    hist_race_pack
        Packed historical race rankings.
    cfg
        Explicit model configuration.

    Returns
    -------
    pm.Model
        The constructed joint model, with the original prior,
        deterministic, likelihood and potential registration order.

    Notes
    -----
    This function assembles the accepted statistical components
    without performing data ingestion, feature construction,
    graph compilation, inference or persistence.

    Validation and construction exceptions propagate to the caller.

    For standalone model construction, call this function outside
    an active PyMC model context.

    If called within an existing model context, ordinary PyMC
    nested model semantics apply. Registrations may propagate to
    the parent model. Construction is not transactional, and a
    construction failure does not guarantee rollback of parent
    registrations.
    """

    validate_model_inputs(
        observations,
        index,
        operators,
        hist_q_pack,
        hist_race_pack,
        cfg=cfg,
    )

    with pm.Model() as model:
        (
            sigma_driver_base,
            theta_z,
            sigma_driver_drift,
            drift_z,
        ) = _build_driver_priors(
            index,
            operators,
            cfg=cfg,
        )

        alpha_dy = _build_driver_latent_states(
            theta_z,
            drift_z,
            sigma_driver_base,
            sigma_driver_drift,
            index,
            operators,
        )

        alpha_dy = pm.Deterministic(
            "alpha_dy",
            alpha_dy,
        )

        sigma_car, car_z = _build_constructor_priors(
            index,
            cfg=cfg,
        )

        car_csy = _build_constructor_latent_states(
            car_z,
            sigma_car,
            operators,
        )

        car_csy = pm.Deterministic(
            "car_csy",
            car_csy,
        )

        (
            gamma_tenure,
            sigma_pace_contrast,
            sigma_pace_level,
            sigma_q_contrast,
            sigma_q_level,
            tau_hist_quali,
            tau_hist_race,
        ) = _build_likelihood_priors(
            cfg=cfg,
        )

        _build_modern_likelihoods(
            observations,
            alpha_dy,
            car_csy,
            gamma_tenure,
            sigma_pace_contrast,
            sigma_pace_level,
            sigma_q_contrast,
            sigma_q_level,
            cfg=cfg,
        )

        _build_historical_likelihoods(
            hist_q_pack,
            hist_race_pack,
            alpha_dy,
            car_csy,
            gamma_tenure,
            tau_hist_quali,
            tau_hist_race,
        )

    return model
