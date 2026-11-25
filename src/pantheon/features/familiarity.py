from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pantheon.config import (
    LIVE_FAMILIARITY_SPEC,
    LIVE_FAMILIARITY_HALF_LIFE_GP,
)

from pantheon.data.ergast import RawTables


"""Organisational familiarity features for the Pantheon model."""

# ==========================================================
# Curated organisational lineage rules
# ==========================================================

LINEAGE_RULES: tuple[tuple[str, int, int, str], ...] = (

    # Enstone
    ("toleman", 1981, 1985, "ENSTONE"),
    ("benetton", 1986, 2001, "ENSTONE"),
    ("renault", 2002, 2011, "ENSTONE"),
    ("lotus_f1", 2012, 2015, "ENSTONE"),
    ("renault", 2016, 2020, "ENSTONE"),
    ("alpine", 2021, 9999, "ENSTONE"),

    # Brackley
    ("bar", 1999, 2005, "BRACKLEY"),
    ("honda", 2006, 2008, "BRACKLEY"),
    ("brawn", 2009, 2009, "BRACKLEY"),
    ("mercedes", 2010, 9999, "BRACKLEY"),

    # Silverstone
    ("jordan", 1991, 2005, "SILVERSTONE"),
    ("mf1", 2006, 2006, "SILVERSTONE"),
    ("midland", 2006, 2006, "SILVERSTONE"),
    ("spyker_mf1", 2006, 2006, "SILVERSTONE"),
    ("spyker", 2007, 2007, "SILVERSTONE"),
    ("force_india", 2008, 2018, "SILVERSTONE"),
    ("racing_point", 2019, 2020, "SILVERSTONE"),
    ("aston_martin", 2021, 9999, "SILVERSTONE"),

    # Faenza
    ("minardi", 1985, 2005, "FAENZA"),
    ("toro_rosso", 2006, 2019, "FAENZA"),
    ("alphatauri", 2020, 2023, "FAENZA"),
    ("rb", 2024, 9999, "FAENZA"),

    # Hinwil
    ("sauber", 1993, 2005, "HINWIL"),
    ("bmw_sauber", 2006, 2009, "HINWIL"),
    ("sauber", 2010, 2018, "HINWIL"),
    ("alfa", 2019, 2023, "HINWIL"),
    ("sauber", 2024, 2025, "HINWIL"),
    ("audi", 2026, 9999, "HINWIL"),

    # Milton Keynes
    ("stewart", 1997, 1999, "MILTON_KEYNES"),
    ("jaguar", 2000, 2004, "MILTON_KEYNES"),
    ("red_bull", 2005, 9999, "MILTON_KEYNES"),

    # Ligier / Prost
    ("ligier", 1976, 1996, "LIGIER_PROST"),
    ("prost", 1997, 2001, "LIGIER_PROST"),

    # Arrows / Footwork
    ("arrows", 1978, 1990, "ARROWS_FOOTWORK"),
    ("footwork", 1991, 1996, "ARROWS_FOOTWORK"),
    ("arrows", 1997, 2002, "ARROWS_FOOTWORK"),

    # March / Leyton House
    ("march", 1987, 1989, "MARCH_LEYTON"),
    ("leyton", 1990, 1991, "MARCH_LEYTON"),
    ("march", 1992, 1992, "MARCH_LEYTON"),

    # Virgin / Marussia / Manor
    ("virgin", 2010, 2011, "VIRGIN_MARUSSIA_MANOR"),
    ("marussia", 2012, 2015, "VIRGIN_MARUSSIA_MANOR"),
    ("manor_marussia", 2015, 2016, "VIRGIN_MARUSSIA_MANOR"),
    ("manor", 2015, 2016, "VIRGIN_MARUSSIA_MANOR"),

    # Team Lotus / Caterham
    ("lotus_racing", 2010, 2011, "TEAM_LOTUS_CATERHAM"),
    ("caterham", 2012, 2014, "TEAM_LOTUS_CATERHAM"),
)


def lineage_from_ref_year(
    constructor_ref: str,
    year: int,
) -> str:
    """Resolve a constructor reference and year to its organisational lineage."""

    constructor_ref = str(constructor_ref)

    year = int(year)

    for ref, start_year, end_year, lineage in LINEAGE_RULES:

        if (
            constructor_ref == ref
            and start_year <= year <= end_year
        ):
            return lineage

    return "LITERAL::" + constructor_ref

# ==========================================================
# Global race chronology
# ==========================================================


def build_race_order(raw: RawTables) -> pd.DataFrame:
    """Construct a continuous chronological Grand Prix index."""

    race_order = raw.races[
        ["raceId", "year", "round", "name"]
    ].copy()

    for col in ["raceId", "year", "round"]:

        race_order[col] = pd.to_numeric(
            race_order[col],
            errors="coerce",
        )

    race_order = (
        race_order
        .dropna(subset=["raceId", "year", "round"])
        .sort_values(
            ["year", "round", "raceId"],
            kind="mergesort",
        )
        .drop_duplicates("raceId")
        .reset_index(drop=True)
    )

    race_order["race_ord"] = np.arange(
        len(race_order),
        dtype=int,
    )

    return race_order

# ==========================================================
# Driver / Grand Prix exposure contexts
# ==========================================================


def build_exposure_contexts(
    raw: RawTables,
    race_order: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct one organisational exposure per driver per GP.

    Exposure is based on result appearances rather than
    actual race starts.

    Historical duplicate driver/race records are collapsed
    to a single representative context.
    """

    results = raw.results[
        ["raceId", "driverId", "constructorId"]
    ].copy()

    drivers = raw.drivers.copy()

    constructors = raw.constructors.copy()

    for col in ["raceId", "driverId", "constructorId"]:

        results[col] = pd.to_numeric(
            results[col],
            errors="coerce",
        )

    drivers["driverId"] = pd.to_numeric(
        drivers["driverId"],
        errors="coerce",
    )

    constructors["constructorId"] = pd.to_numeric(
        constructors["constructorId"],
        errors="coerce",
    )

    driver_ref_col = (
        "driverRef"
        if "driverRef" in drivers.columns
        else "driver"
    )

    constructor_ref_col = (
        "constructorRef"
        if "constructorRef" in constructors.columns
        else "constructor"
    )

    constructor_name_col = (
        "name"
        if "name" in constructors.columns
        else constructor_ref_col
    )

    # ------------------------------------------------------
    # Assemble result appearance contexts
    # ------------------------------------------------------

    contexts = (
        results
        .merge(
            race_order,
            on="raceId",
            how="left",
            validate="many_to_one",
        )
        .merge(
            drivers[
                ["driverId", driver_ref_col]
            ],
            on="driverId",
            how="left",
            validate="many_to_one",
        )
        .merge(
            constructors[
                [
                    "constructorId",
                    constructor_ref_col,
                    constructor_name_col,
                ]
            ].drop_duplicates("constructorId"),
            on="constructorId",
            how="left",
            validate="many_to_one",
        )
    )

    contexts = contexts.rename(
        columns={
            driver_ref_col: "driver",
            constructor_ref_col: "constructorRef",
            constructor_name_col: "constructor",
        }
    )

    contexts["driver"] = (
        contexts["driver"].astype(str)
    )

    contexts["constructorRef"] = (
        contexts["constructorRef"].astype(str)
    )

    contexts = contexts.dropna(
        subset=[
            "raceId",
            "driverId",
            "constructorId",
            "year",
            "round",
            "race_ord",
        ]
    ).copy()

    contexts["year"] = (
        contexts["year"].astype(int)
    )

    contexts["race_ord"] = (
        contexts["race_ord"].astype(int)
    )

    # ------------------------------------------------------
    # Assign corrected organisational lineages
    # ------------------------------------------------------

    contexts["lineage"] = [

        lineage_from_ref_year(ref, year)

        for ref, year in zip(
            contexts["constructorRef"],
            contexts["year"],
        )
    ]

    # ------------------------------------------------------
    # Explicit race-name lookup
    # ------------------------------------------------------

    race_name_lookup = (
        raw.races[
            ["raceId", "name"]
        ]
        .drop_duplicates("raceId")
        .rename(
            columns={"name": "race_name"}
        )
    )

    if "race_name" in contexts.columns:

        contexts = contexts.drop(
            columns=["race_name"]
        )

    contexts = contexts.merge(
        race_name_lookup,
        on="raceId",
        how="left",
        validate="many_to_one",
    )

    # ------------------------------------------------------
    # Structural duplicate safety check
    # ------------------------------------------------------

    duplicate_rows = contexts.loc[
        contexts.duplicated(
            ["raceId", "driverId"],
            keep=False,
        )
    ].copy()

    if not duplicate_rows.empty:

        duplicate_summary = (
            duplicate_rows
            .groupby(
                ["raceId", "driverId"],
                as_index=False,
            )
            .agg(
                year=("year", "first"),
                n_lineages=("lineage", "nunique"),
            )
        )

        ambiguous = duplicate_summary.loc[
            duplicate_summary["year"].ge(1982)
            & duplicate_summary["n_lineages"].gt(1)
        ]

        if not ambiguous.empty:

            raise RuntimeError(
                "Found a 1982+ duplicate driver/race "
                "spanning multiple organisational lineages.\n\n"
                + ambiguous.to_string(index=False)
            )

    # ------------------------------------------------------
    # Collapse to one exposure per driver per GP
    # ------------------------------------------------------

    contexts = (
        contexts
        .sort_values(
            [
                "driverId",
                "race_ord",
                "constructorId",
            ],
            kind="mergesort",
        )
        .drop_duplicates(
            ["raceId", "driverId"],
            keep="first",
        )
        .sort_values(
            ["driverId", "race_ord"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    if contexts.duplicated(
        ["raceId", "driverId"]
    ).any():

        raise RuntimeError(
            "Duplicate driver/race rows remain after collapse."
        )

    return contexts

# ==========================================================
# Organisational familiarity exposure history
# ==========================================================


def build_exposure_history(
    contexts: pd.DataFrame,
    *,
    half_life: float = LIVE_FAMILIARITY_HALF_LIFE_GP,
) -> dict[tuple[int, str], dict[str, np.ndarray]]:
    """
    Construct post-exposure familiarity histories.

    Each driver-lineage pair stores chronological race ordinals
    and the familiarity stock immediately after each exposure.
    """

    if not np.isfinite(half_life) or half_life <= 0:

        raise ValueError(
            "Familiarity half-life must be finite and positive."
        )

    history = {}

    for (driver_id, lineage), grp in contexts.groupby(
        ["driverId", "lineage"],
        sort=False,
    ):

        g = grp.sort_values("race_ord").copy()

        ords = (
            g["race_ord"]
            .astype(int)
            .to_numpy()
        )

        stock_after = np.zeros(
            len(g),
            dtype=float,
        )

        previous_stock_after = 0.0
        previous_ord = None

        for j, race_ord in enumerate(ords):

            if previous_ord is None:

                stock_before = 0.0

            else:

                missed = max(
                    0,
                    int(race_ord)
                    - int(previous_ord)
                    - 1,
                )

                stock_before = (
                    previous_stock_after
                    * 0.5 ** (
                        missed / half_life
                    )
                )

            current_stock_after = (
                stock_before + 1.0
            )

            stock_after[j] = current_stock_after

            previous_stock_after = current_stock_after

            previous_ord = int(race_ord)

        history[
            (int(driver_id), str(lineage))
        ] = {
            "race_ord": ords,
            "stock_after": stock_after,
        }

    return history

# ==========================================================
# Pre-observation organisational familiarity
# ==========================================================


def familiarity_before_observation(
    history: dict[tuple[int, str], dict[str, np.ndarray]],
    driver_id: int,
    lineage: str,
    race_ord: int,
    *,
    half_life: float = LIVE_FAMILIARITY_HALF_LIFE_GP,
    scale: float = 18.0,
) -> float:
    """
    Calculate organisational familiarity entering a GP.

    Uses the most recent exposure strictly before the
    observation, regardless of whether the driver has
    a result appearance at the current GP.

    The supplied half-life must match the half-life used
    to construct the exposure history.
    """

    key = (
        int(driver_id),
        str(lineage),
    )

    if key not in history:
        return 0.0

    hist = history[key]

    ords = hist["race_ord"]

    # Find the final exposure strictly before this GP.
    pos = (
        np.searchsorted(
            ords,
            int(race_ord),
            side="left",
        )
        - 1
    )

    if pos < 0:
        return 0.0

    last_ord = int(
        ords[pos]
    )

    stock_after = float(
        hist["stock_after"][pos]
    )

    missed = max(
        0,
        int(race_ord) - last_ord - 1,
    )

    stock_before = (
        stock_after
        * 0.5 ** (
            missed / half_life
        )
    )

    return float(
        np.tanh(
            np.asarray(
                stock_before,
                dtype=float,
            )
            / scale
        )
    )

# ==========================================================
# Constructor metadata lookup
# ==========================================================


def build_constructor_lookup(
    raw: RawTables,
) -> pd.DataFrame:
    """Construct a unique constructor ID to reference lookup."""

    constructor_lookup = raw.constructors[
        ["constructorId", "constructorRef"]
    ].copy()

    constructor_lookup["constructorId"] = pd.to_numeric(
        constructor_lookup["constructorId"],
        errors="coerce",
    )

    constructor_lookup = (
        constructor_lookup
        .dropna(
            subset=[
                "constructorId",
                "constructorRef",
            ]
        )
        .drop_duplicates("constructorId")
    )

    constructor_lookup["constructorId"] = (
        constructor_lookup["constructorId"].astype(int)
    )

    return constructor_lookup

# ==========================================================
# Observation-safe familiarity attachment
# ==========================================================


def prepare_observations(
    df: pd.DataFrame,
    race_order: pd.DataFrame,
    constructor_lookup: pd.DataFrame,
    history: dict[tuple[int, str], dict[str, np.ndarray]],
    *,
    label: str,
    half_life: float = LIVE_FAMILIARITY_HALF_LIFE_GP,
    scale: float = 18.0,
    familiarity_col: str = "memory_20gp_raw",
) -> pd.DataFrame:
    """
    Attach organisational familiarity to arbitrary observations.

    Each observation is resolved independently using its
    race, driver and constructor identifiers.

    A corresponding result appearance at the current race
    is not required.
    """

    out = df.copy()

    # ------------------------------------------------------
    # Remove stale helper columns
    # ------------------------------------------------------

    stale = [
        "race_ord",
        "_year_lookup",
        "constructorRef_32f2",
        "lineage_32f2",
    ]

    out = out.drop(
        columns=[
            c for c in stale
            if c in out.columns
        ],
        errors="ignore",
    )

    # ------------------------------------------------------
    # Race metadata and fallback year
    # ------------------------------------------------------

    race_meta = (
        race_order[
            [
                "raceId",
                "year",
                "race_ord",
            ]
        ]
        .rename(
            columns={
                "year": "_year_lookup",
            }
        )
    )

    out = out.merge(
        race_meta,
        on="raceId",
        how="left",
        validate="many_to_one",
    )

    if "year" not in out.columns:

        out["year"] = out["_year_lookup"]

    else:

        out["year"] = (
            pd.to_numeric(
                out["year"],
                errors="coerce",
            )
            .fillna(
                out["_year_lookup"]
            )
        )

    # ------------------------------------------------------
    # Constructor metadata
    # ------------------------------------------------------

    out = out.merge(
        constructor_lookup.rename(
            columns={
                "constructorRef":
                    "constructorRef_32f2",
            }
        ),
        on="constructorId",
        how="left",
        validate="many_to_one",
    )

    if out["race_ord"].isna().any():

        raise RuntimeError(
            f"{label}: missing race_ord "
            "after race lookup."
        )

    if out["constructorRef_32f2"].isna().any():

        bad = out.loc[
            out["constructorRef_32f2"].isna(),
            [
                "raceId",
                "driverId",
                "constructorId",
            ],
        ]

        raise RuntimeError(
            f"{label}: constructorRef lookup failed:\n"
            + bad.head(20).to_string(index=False)
        )

    # ------------------------------------------------------
    # Resolve organisational lineage
    # ------------------------------------------------------

    out["lineage_32f2"] = [

        lineage_from_ref_year(ref, year)

        for ref, year in zip(
            out["constructorRef_32f2"],
            out["year"],
        )
    ]

    # ------------------------------------------------------
    # Calculate pre-observation familiarity
    # ------------------------------------------------------

    values = []

    for driver_id, lineage, race_ord in zip(
        out["driverId"],
        out["lineage_32f2"],
        out["race_ord"],
    ):

        values.append(
            familiarity_before_observation(
                history,
                driver_id,
                lineage,
                race_ord,
                half_life=half_life,
                scale=scale,
            )
        )

    out[familiarity_col] = np.asarray(
        values,
        dtype=float,
    )

    return out

# ==========================================================
# Locked production familiarity interface
# ==========================================================


@dataclass(frozen=True, eq=False)
class FamiliarityModel:
    """
    Organisational familiarity inputs for the production model.

    The production specification is locked to a 20-GP
    half-life with a saturation scale of 18.
    """

    race_order: pd.DataFrame

    contexts: pd.DataFrame

    constructor_lookup: pd.DataFrame

    history: dict[
        tuple[int, str],
        dict[str, np.ndarray],
    ]

    specification: str = field(
        default=LIVE_FAMILIARITY_SPEC,
        init=False,
    )

    half_life: float = field(
        default=LIVE_FAMILIARITY_HALF_LIFE_GP,
        init=False,
    )

    scale: float = field(
        default=18.0,
        init=False,
    )

    @property
    def familiarity_col(self) -> str:
        """Name of the production raw familiarity column."""

        return f"{self.specification}_raw"

    def query(
        self,
        driver_id: int,
        lineage: str,
        race_ord: int,
    ) -> float:
        """Return familiarity strictly before an observation."""

        return familiarity_before_observation(
            self.history,
            driver_id,
            lineage,
            race_ord,
            half_life=self.half_life,
            scale=self.scale,
        )

    def prepare(
        self,
        df: pd.DataFrame,
        *,
        label: str,
    ) -> pd.DataFrame:
        """Attach locked production familiarity to observations."""

        return prepare_observations(
            df,
            self.race_order,
            self.constructor_lookup,
            self.history,
            label=label,
            half_life=self.half_life,
            scale=self.scale,
            familiarity_col=self.familiarity_col,
        )

    def build_lookup(
        self,
        df_pace: pd.DataFrame,
        df_quali: pd.DataFrame,
    ) -> "FamiliarityLookup":
        """
        Construct the canonical production familiarity lookup.

        All three sources are evaluated using the same
        locked familiarity history and specification.
        """

        contexts = self.prepare(
            self.contexts,
            label="contexts",
        )

        pace_obs = self.prepare(
            df_pace,
            label="pace",
        )

        quali_obs = self.prepare(
            df_quali,
            label="qualifying",
        )

        return build_familiarity_lookup(
            contexts,
            pace_obs,
            quali_obs,
        )

def build_familiarity_model(
    raw: RawTables,
) -> FamiliarityModel:
    """
    Construct the locked production familiarity model.

    This is the primary entry point for downstream
    production feature construction.
    """

    race_order = build_race_order(raw)

    contexts = build_exposure_contexts(
        raw,
        race_order,
    )

    constructor_lookup = build_constructor_lookup(raw)

    history = build_exposure_history(
        contexts,
        half_life=LIVE_FAMILIARITY_HALF_LIFE_GP,
    )

    return FamiliarityModel(
        race_order=race_order,
        contexts=contexts,
        constructor_lookup=constructor_lookup,
        history=history,
    )

# ==========================================================
# Canonical driver / GP familiarity lookup
# ==========================================================


FAMILIARITY_CONSISTENCY_TOLERANCE = 1.0e-10


@dataclass(frozen=True, eq=False)
class FamiliarityLookup:
    """
    Canonical driver/GP familiarity values and audit tables.

    The lookup includes observation-only contexts without
    adding those contexts to the exposure history.
    """

    driver_event_cov: pd.DataFrame

    source_union: pd.DataFrame

    consistency: pd.DataFrame

    @property
    def n_source_rows(self) -> int:

        return len(self.source_union)

    @property
    def n_unique_contexts(self) -> int:

        return len(self.driver_event_cov)

    @property
    def n_multi_source_contexts(self) -> int:

        return int(
            self.consistency["n_sources"].gt(1).sum()
        )

    @property
    def max_spread(self) -> float:

        if self.consistency.empty:
            return 0.0

        return float(
            self.consistency["spread"].max()
        )


def build_familiarity_lookup(
    contexts: pd.DataFrame,
    pace_obs: pd.DataFrame,
    quali_obs: pd.DataFrame,
) -> FamiliarityLookup:
    """
    Consolidate the three production familiarity sources.

    Source priority follows the original production notebook:

        1. Result exposure contexts
        2. Race pace observations
        3. Timed qualifying observations

    Overlapping driver/GP keys must agree within the
    original production consistency tolerance.
    """

    memory_col = f"{LIVE_FAMILIARITY_SPEC}_raw"

    keys = [
        "raceId",
        "driverId",
    ]

    required_cols = set(
        keys + [memory_col]
    )

    sources = [
        ("contexts_32f", contexts),
        ("pace_obs_32f2", pace_obs),
        ("quali_obs_32f2", quali_obs),
    ]

    source_frames = []

    # ------------------------------------------------------
    # Prepare each source
    # ------------------------------------------------------

    for label, df in sources:

        missing_cols = (
            required_cols - set(df.columns)
        )

        if missing_cols:

            raise RuntimeError(
                f"{label} is missing required columns: "
                f"{sorted(missing_cols)}"
            )

        frame = (
            df[keys + [memory_col]]
            .copy()
            .rename(
                columns={
                    memory_col: "tenure_raw",
                }
            )
        )

        frame["source_32h"] = label

        source_frames.append(frame)

    # ------------------------------------------------------
    # Combine all familiarity sources
    # ------------------------------------------------------

    source_union = pd.concat(
        source_frames,
        ignore_index=True,
    )

    source_union["tenure_raw"] = pd.to_numeric(
        source_union["tenure_raw"],
        errors="coerce",
    )

    if source_union[keys].isna().any().any():

        raise RuntimeError(
            "Missing driver/GP identifiers found in "
            "combined familiarity sources."
        )

    if source_union["tenure_raw"].isna().any():

        raise RuntimeError(
            "Missing familiarity values found in the "
            "combined 20-GP familiarity sources."
        )

    if not np.isfinite(
        source_union["tenure_raw"].to_numpy(
            dtype=float,
        )
    ).all():

        raise RuntimeError(
            "Non-finite familiarity values found "
            "in combined sources."
        )

    # ------------------------------------------------------
    # Verify cross-source consistency
    # ------------------------------------------------------

    consistency = (
        source_union
        .groupby(
            keys,
            as_index=False,
        )
        .agg(
            n_rows=(
                "tenure_raw",
                "size",
            ),
            n_sources=(
                "source_32h",
                "nunique",
            ),
            min_familiarity=(
                "tenure_raw",
                "min",
            ),
            max_familiarity=(
                "tenure_raw",
                "max",
            ),
        )
    )

    consistency["spread"] = (
        consistency["max_familiarity"]
        - consistency["min_familiarity"]
    )

    conflicts = consistency.loc[
        consistency["spread"].abs()
        > FAMILIARITY_CONSISTENCY_TOLERANCE
    ]

    if not conflicts.empty:

        raise RuntimeError(
            "Familiarity sources disagree for at least "
            "one driver/race.\n\n"
            + conflicts
            .sort_values(
                "spread",
                ascending=False,
            )
            .head(30)
            .to_string(index=False)
        )

    # ------------------------------------------------------
    # Collapse to one value per driver / GP
    # ------------------------------------------------------

    driver_event_cov = (
        source_union
        .groupby(
            keys,
            as_index=False,
        )
        .agg(
            tenure_raw=(
                "tenure_raw",
                "first",
            )
        )
    )

    if driver_event_cov.duplicated(keys).any():

        raise RuntimeError(
            "driver_event_cov is not unique "
            "by raceId + driverId."
        )

    return FamiliarityLookup(
        driver_event_cov=driver_event_cov,
        source_union=source_union,
        consistency=consistency,
    )

def attach_centered_familiarity(
    df: pd.DataFrame,
    driver_event_cov: pd.DataFrame,
    group_cols: str | list[str],
    *,
    label: str = "Observations",
) -> pd.DataFrame:
    """
    Attach canonical familiarity and centre within observation groups.

    Familiarity is matched at the driver/GP level using raceId
    and driverId. Missing familiarity is treated as an error.

    Centring uses the unweighted arithmetic mean within each
    supplied group, preserving the final production methodology.

    Typical grouping columns are:

    - Race pace: raceId.
    - Timed qualifying: raceId and session.
    - Historical rankings: raceId.

    Neither input DataFrame is modified.
    """

    existing = [
        col
        for col in ["tenure_raw", "tenure_c"]
        if col in df.columns
    ]

    if existing:
        raise ValueError(
            f"{label}: familiarity columns already exist: "
            f"{existing}."
        )

    out = df.merge(
        driver_event_cov[
            [
                "raceId",
                "driverId",
                "tenure_raw",
            ]
        ],
        on=[
            "raceId",
            "driverId",
        ],
        how="left",
        validate="many_to_one",
    )

    missing_mask = out["tenure_raw"].isna()

    missing = int(missing_mask.sum())

    if missing:

        diagnostic_cols = [
            col
            for col in [
                "raceId",
                "year",
                "round",
                "session",
                "driverId",
                "driver",
                "constructorId",
            ]
            if col in out.columns
        ]

        missing_rows = (
            out.loc[
                missing_mask,
                diagnostic_cols,
            ]
            .head(30)
        )

        raise RuntimeError(
            f"{label}: familiarity lookup failed for "
            f"{missing} observations.\n"
            f"{missing_rows.to_string(index=False)}"
        )

    out["tenure_c"] = (
        out["tenure_raw"]
        - out.groupby(group_cols)["tenure_raw"].transform(
            "mean"
        )
    )

    return out
