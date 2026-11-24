"""Live-season data augmentation for the Pantheon model."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
from dataclasses import fields
import warnings

import numpy as np
import pandas as pd

from pantheon.config import Config
from pantheon.data.ergast import RawTables
from pantheon.data.jolpica import CacheMode, JolpicaClient
from pantheon.data.transforms import (
    finite_int,
    lap_time_to_ms,
    max_numeric_id,
    align_columns,
    append_unique,
)


@dataclass
class LiveSeasonResult:
    """Metadata and coverage from a live-season augmentation."""

    year: int
    schedule: pd.DataFrame
    completed_rounds: tuple[int, ...]
    coverage: "LiveSeasonCoverage"
    metadata_baseline: "MetadataBaseline"
    race_id_by_round: dict[int, int]
    unknown_circuit_refs: tuple[str, ...]

    @property
    def completed_grands_prix(self) -> int:
        return len(self.completed_rounds)

    @property
    def scheduled_grands_prix(self) -> int:
        return len(self.schedule)

    @property
    def latest_completed_round(self) -> int | None:
        return max(self.completed_rounds, default=None)

    @property
    def season_fraction(self) -> float:
        if self.scheduled_grands_prix == 0:
            return 0.0

        return (
            self.completed_grands_prix
            / self.scheduled_grands_prix
        )

def _snapshot_paths(
    cache_dir: Path,
    year: int,
) -> dict[str, Path]:
    """Return paths for the converted live-season tables."""

    table_dir = cache_dir / "ergast_compatible"

    suffix = f"{year}_live.csv"

    return {
        "races": table_dir / f"races_{suffix}",
        "results": table_dir / f"results_{suffix}",
        "qualifying": table_dir / f"qualifying_{suffix}",
        "laps": table_dir / f"lap_times_{suffix}",
        "drivers": table_dir / f"new_drivers_{suffix}",
        "constructors": table_dir / f"new_constructors_{suffix}",
        "status": table_dir / f"new_status_{suffix}",
    }

def _remove_live_event_rows(
    raw: RawTables,
    year: int,
) -> set[int]:
    """Remove existing live-season events, retaining metadata."""

    existing_race_ids = set(
        pd.to_numeric(
            raw.races.loc[
                pd.to_numeric(
                    raw.races["year"],
                    errors="coerce",
                ) == year,
                "raceId",
            ],
            errors="coerce",
        )
        .dropna()
        .astype(int)
    )

    if not existing_race_ids:
        return existing_race_ids

    for name in [
        "results",
        "qualifying",
        "laps",
        "races",
    ]:

        frame = getattr(raw, name)

        keep = ~pd.to_numeric(
            frame["raceId"],
            errors="coerce",
        ).isin(existing_race_ids)

        setattr(
            raw,
            name,
            frame.loc[keep].copy(),
        )

    return existing_race_ids

def _restore_prior_metadata(
    raw: RawTables,
    snapshot_paths: dict[str, Path],
) -> None:
    """Restore previously allocated live-season metadata identifiers."""

    metadata_keys = {
        "drivers": "driverId",
        "constructors": "constructorId",
        "status": "statusId",
    }

    for name, key in metadata_keys.items():

        path = snapshot_paths[name]

        if not path.exists():
            continue

        dtype = {
            key: "int64",
        }

        if name == "drivers":

            dtype["number"] = object

        restored = pd.read_csv(
            path,
            dtype=dtype,
        )

        if restored.empty:
            continue

        combined = append_unique(
            getattr(raw, name),
            restored,
            subset=[key],
        )

        setattr(
            raw,
            name,
            combined,
        )

@dataclass
class LiveSeasonPages:
    """Raw Jolpica responses for a live season."""

    race_pages: list[dict]
    result_pages: list[dict]
    qualifying_pages: list[dict]


def _retrieve_season_pages(
    client: JolpicaClient,
    year: int,
    *,
    refresh: bool = False,
) -> LiveSeasonPages:
    """Retrieve schedule, results and qualifying responses."""

    if client.mode == CacheMode.OFFLINE:
        mode = CacheMode.OFFLINE

    elif refresh:
        mode = CacheMode.REFRESH

    else:
        mode = CacheMode.CACHED

    return LiveSeasonPages(
        race_pages=client.pages(
            f"{year}/races",
            mode=mode,
        ),
        result_pages=client.pages(
            f"{year}/results",
            mode=mode,
        ),
        qualifying_pages=client.pages(
            f"{year}/qualifying",
            mode=mode,
        ),
    )


def _race_records(
    pages: list[dict],
) -> list[dict]:
    """Extract race records from paginated Jolpica responses."""

    races = []

    for page in pages:

        races.extend(
            page["MRData"]["RaceTable"].get(
                "Races",
                [],
            )
        )

    return races


def _build_schedule_lookup(
    race_pages: list[dict],
) -> dict[int, dict]:
    """Index the full scheduled calendar by round."""

    race_by_round = {}

    for race in _race_records(race_pages):

        rr = finite_int(race.get("round"))

        if rr is not None:
            race_by_round[rr] = race

    return race_by_round

def _discover_completed_rounds(
    result_pages: list[dict],
    race_by_round: dict[int, dict],
) -> tuple[int, ...]:
    """Identify completed rounds from actual race results."""

    completed = set()

    for race in _race_records(result_pages):

        if not race.get("Results", []):
            continue

        rr = finite_int(race.get("round"))

        if rr is not None:
            completed.add(rr)

    if not completed:
        raise RuntimeError(
            "Jolpica returned no completed Grand Prix results."
        )

    missing_schedule_rounds = sorted(
        completed - set(race_by_round)
    )

    if missing_schedule_rounds:
        raise RuntimeError(
            "Results exist for rounds not present in "
            f"the schedule: {missing_schedule_rounds}"
        )

    return tuple(sorted(completed))

def _retrieve_lap_pages(
    client: JolpicaClient,
    year: int,
    completed_rounds: tuple[int, ...],
    *,
    refresh: bool = False,
) -> dict[int, list[dict]]:
    """Retrieve lap timing for completed rounds only."""

    if not completed_rounds:
        raise RuntimeError(
            "Cannot retrieve laps without completed rounds."
        )

    latest_completed_round = max(completed_rounds)

    lap_pages_by_round = {}

    for rr in sorted(completed_rounds):

        if client.mode == CacheMode.OFFLINE:

            mode = CacheMode.OFFLINE

        elif refresh and rr == latest_completed_round:

            mode = CacheMode.REFRESH

        else:

            mode = CacheMode.CACHED

        lap_pages_by_round[rr] = client.pages(
            f"{year}/{rr}/laps",
            mode=mode,
        )

    return lap_pages_by_round

@dataclass
class LiveSeasonObservations:
    """Intermediate observations before local ID allocation."""

    results: pd.DataFrame
    qualifying: pd.DataFrame
    laps: pd.DataFrame

    driver_meta: dict[str, dict]
    constructor_meta: dict[str, dict]

def _build_api_observations(
    pages: LiveSeasonPages,
    lap_pages_by_round: dict[int, list[dict]],
    completed_rounds: tuple[int, ...],
) -> LiveSeasonObservations:
    """Convert Jolpica responses into intermediate observations."""

    driver_meta = {}
    constructor_meta = {}

    def remember_metadata(driver, constructor):

        driver_ref = driver.get("driverId")

        if driver_ref:
            driver_meta[str(driver_ref)] = driver

        constructor_ref = constructor.get("constructorId")

        if constructor_ref:
            constructor_meta[str(constructor_ref)] = constructor

    # ------------------------------------------------------
    # Race results
    # ------------------------------------------------------

    result_rows = []

    for race in _race_records(pages.result_pages):

        rr = finite_int(race.get("round"))

        if rr is None:
            continue

        for result in race.get("Results", []):

            driver = result.get("Driver", {})
            constructor = result.get("Constructor", {})

            remember_metadata(driver, constructor)

            race_time = result.get("Time", {})
            fastest_lap = result.get("FastestLap", {})

            result_rows.append({
                "round": rr,
                "driverRef": str(driver.get("driverId")),
                "constructorRef": str(
                    constructor.get("constructorId")
                ),
                "number": result.get("number"),
                "position": result.get("position"),
                "positionText": result.get("positionText"),
                "points": result.get("points"),
                "grid": result.get("grid"),
                "laps": result.get("laps"),
                "status": result.get("status", ""),
                "time": race_time.get("time"),
                "milliseconds": race_time.get("millis"),
                "fastestLap": fastest_lap.get("lap"),
                "rank": fastest_lap.get("rank"),
                "fastestLapTime": fastest_lap.get(
                    "Time", {}
                ).get("time"),
                "fastestLapSpeed": fastest_lap.get(
                    "AverageSpeed", {}
                ).get("speed"),
            })

    api_results = pd.DataFrame(result_rows)

    if api_results.empty:
        raise RuntimeError(
            "No completed Grand Prix results returned."
        )

    api_results = (
        api_results
        .drop_duplicates(
            subset=["round", "driverRef"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    if set(api_results["round"]) != set(completed_rounds):
        raise RuntimeError(
            "Result observations do not match completed rounds."
        )

    # ------------------------------------------------------
    # Qualifying observations
    # ------------------------------------------------------

    qualifying_rows = []

    for race in _race_records(pages.qualifying_pages):

        rr = finite_int(race.get("round"))

        if rr is None or rr not in completed_rounds:
            continue

        for result in race.get("QualifyingResults", []):

            driver = result.get("Driver", {})
            constructor = result.get("Constructor", {})

            remember_metadata(driver, constructor)

            qualifying_rows.append({
                "round": rr,
                "driverRef": str(driver.get("driverId")),
                "constructorRef": str(
                    constructor.get("constructorId")
                ),
                "number": result.get("number"),
                "position": result.get("position"),
                "q1": result.get("Q1"),
                "q2": result.get("Q2"),
                "q3": result.get("Q3"),
            })

    api_qualifying = pd.DataFrame(qualifying_rows)

    if api_qualifying.empty:
        raise RuntimeError(
            "No live-season qualifying data returned."
        )

    api_qualifying = (
        api_qualifying
        .drop_duplicates(
            subset=["round", "driverRef"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    missing_quali_rounds = sorted(
        set(completed_rounds)
        - set(api_qualifying["round"])
    )

    if missing_quali_rounds:
        raise RuntimeError(
            "Qualifying observations missing for completed "
            f"rounds: {missing_quali_rounds}. "
            "Rerun later rather than fit incomplete data."
        )

    # ------------------------------------------------------
    # Lap timing observations
    # ------------------------------------------------------

    lap_rows = []

    for rr in sorted(completed_rounds):

        round_pages = lap_pages_by_round[rr]

        for race in _race_records(round_pages):

            for lap_object in race.get("Laps", []):

                lap_number = finite_int(
                    lap_object.get("number")
                )

                for timing in lap_object.get("Timings", []):

                    lap_rows.append({
                        "round": rr,
                        "lap": lap_number,
                        "driverRef": str(
                            timing.get("driverId")
                        ),
                        "position": timing.get("position"),
                        "time": timing.get("time"),
                    })

    api_laps = pd.DataFrame(lap_rows)

    if api_laps.empty:
        raise RuntimeError(
            "No live-season lap timing returned."
        )

    api_laps = (
        api_laps
        .drop_duplicates(
            subset=["round", "lap", "driverRef"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    missing_lap_rounds = sorted(
        set(completed_rounds)
        - set(api_laps["round"])
    )

    if missing_lap_rounds:
        raise RuntimeError(
            "Lap timing observations missing for completed "
            f"rounds: {missing_lap_rounds}. "
            "Rerun later rather than fit incomplete data."
        )

    return LiveSeasonObservations(
        results=api_results,
        qualifying=api_qualifying,
        laps=api_laps,
        driver_meta=driver_meta,
        constructor_meta=constructor_meta,
    )

def _allocate_race_ids(
    raw: RawTables,
    completed_rounds: tuple[int, ...],
    snapshot_paths: dict[str, Path],
) -> dict[int, int]:
    """Preserve existing race IDs and allocate new IDs."""

    prior_races = None

    if snapshot_paths["races"].exists():

        try:
            prior_races = pd.read_csv(
                snapshot_paths["races"]
            )

        except Exception:
            prior_races = None

    race_id_by_round = {}

    if (
        prior_races is not None
        and {"raceId", "round"}.issubset(
            prior_races.columns
        )
    ):

        prior_map = (
            prior_races[["raceId", "round"]]
            .dropna()
            .copy()
        )

        for row in prior_map.itertuples(index=False):

            race_id_by_round[int(row.round)] = int(
                row.raceId
            )

    next_race_id = max(
        max_numeric_id(raw.races, "raceId"),
        max(race_id_by_round.values(), default=0),
    ) + 1

    for rr in completed_rounds:

        if rr not in race_id_by_round:

            race_id_by_round[rr] = next_race_id

            next_race_id += 1

    return race_id_by_round

def _build_circuit_lookup(
    cfg: Config,
    race_by_round: dict[int, dict],
    completed_rounds: tuple[int, ...],
) -> tuple[dict[str, int], list[str]]:
    """Map known circuit references to historical Ergast IDs."""

    circuit_ref_to_id = {}

    circuits_path = Path(cfg.data_dir) / "circuits.csv"

    if circuits_path.exists():

        circuits_local = pd.read_csv(circuits_path)

        if {"circuitId", "circuitRef"}.issubset(
            circuits_local.columns
        ):

            circuit_ref_to_id = {
                str(ref): int(cid)
                for cid, ref in zip(
                    circuits_local["circuitId"],
                    circuits_local["circuitRef"],
                )
            }

    unknown_circuit_refs = set()

    for rr in completed_rounds:

        circuit_ref = (
            race_by_round[rr]
            .get("Circuit", {})
            .get("circuitId")
        )

        if (
            circuit_ref is not None
            and str(circuit_ref) not in circuit_ref_to_id
        ):

            unknown_circuit_refs.add(
                str(circuit_ref)
            )

    return (
        circuit_ref_to_id,
        sorted(unknown_circuit_refs),
    )

@dataclass
class LiveSeasonIdentifiers:
    """Metadata identifiers allocated for live-season observations."""

    driver_ref_to_id: dict[str, int]
    constructor_ref_to_id: dict[str, int]
    status_text_to_id: dict[str, int]

    new_driver_refs: list[str]
    new_constructor_refs: list[str]
    unseen_statuses: list[str]

def _allocate_driver_ids(
    raw: RawTables,
    observations: LiveSeasonObservations,
) -> tuple[dict[str, int], list[str]]:
    """Preserve existing driver IDs and allocate new ones."""

    existing_driver_ref_to_id = {
        str(ref): int(driver_id)
        for driver_id, ref in zip(
            raw.drivers["driverId"],
            raw.drivers["driverRef"],
        )
    }

    api_driver_refs = set(
        observations.results["driverRef"].dropna()
    )

    api_driver_refs.update(
        observations.qualifying["driverRef"].dropna()
    )

    api_driver_refs.update(
        observations.laps["driverRef"].dropna()
    )

    driver_ref_to_id = existing_driver_ref_to_id.copy()

    new_driver_refs = sorted(
        api_driver_refs - set(existing_driver_ref_to_id)
    )

    next_driver_id = (
        max_numeric_id(raw.drivers, "driverId") + 1
    )

    for i, ref in enumerate(new_driver_refs):

        driver_ref_to_id[ref] = next_driver_id + i

    return driver_ref_to_id, new_driver_refs

def _allocate_constructor_ids(
    raw: RawTables,
    observations: LiveSeasonObservations,
) -> tuple[dict[str, int], list[str]]:
    """Preserve existing constructor IDs and allocate new ones."""

    required_columns = {
        "constructorId",
        "constructorRef",
    }

    if not required_columns.issubset(
        raw.constructors.columns
    ):
        raise RuntimeError(
            "constructors.csv with constructorRef is required."
        )

    existing_constructor_ref_to_id = {
        str(ref): int(constructor_id)
        for constructor_id, ref in zip(
            raw.constructors["constructorId"],
            raw.constructors["constructorRef"],
        )
    }

    api_constructor_refs = set(
        observations.results["constructorRef"].dropna()
    )

    api_constructor_refs.update(
        observations.qualifying["constructorRef"].dropna()
    )

    constructor_ref_to_id = (
        existing_constructor_ref_to_id.copy()
    )

    new_constructor_refs = sorted(
        api_constructor_refs
        - set(existing_constructor_ref_to_id)
    )

    next_constructor_id = (
        max_numeric_id(
            raw.constructors,
            "constructorId",
        ) + 1
    )

    for i, ref in enumerate(new_constructor_refs):

        constructor_ref_to_id[ref] = (
            next_constructor_id + i
        )

    return constructor_ref_to_id, new_constructor_refs

def _allocate_status_ids(
    raw: RawTables,
    observations: LiveSeasonObservations,
) -> tuple[dict[str, int], list[str]]:
    """Preserve existing status IDs and allocate new ones."""

    existing_status_text_to_id = {
        str(status).strip().casefold(): int(status_id)
        for status_id, status in zip(
            raw.status["statusId"],
            raw.status["status"],
        )
    }

    status_text_to_id = (
        existing_status_text_to_id.copy()
    )

    statuses_live = sorted({
        str(value).strip()
        for value in observations.results["status"].dropna()
        if str(value).strip()
    })

    unseen_statuses = [
        status_text
        for status_text in statuses_live
        if status_text.casefold() not in status_text_to_id
    ]

    next_status_id = (
        max_numeric_id(raw.status, "statusId") + 1
    )

    for i, status_text in enumerate(unseen_statuses):

        status_text_to_id[
            status_text.casefold()
        ] = next_status_id + i

    return status_text_to_id, unseen_statuses

def _allocate_metadata_ids(
    raw: RawTables,
    observations: LiveSeasonObservations,
) -> LiveSeasonIdentifiers:
    """Allocate all metadata identifiers for a live season."""

    driver_ref_to_id, new_driver_refs = (
        _allocate_driver_ids(raw, observations)
    )

    constructor_ref_to_id, new_constructor_refs = (
        _allocate_constructor_ids(raw, observations)
    )

    status_text_to_id, unseen_statuses = (
        _allocate_status_ids(raw, observations)
    )

    return LiveSeasonIdentifiers(
        driver_ref_to_id=driver_ref_to_id,
        constructor_ref_to_id=constructor_ref_to_id,
        status_text_to_id=status_text_to_id,
        new_driver_refs=new_driver_refs,
        new_constructor_refs=new_constructor_refs,
        unseen_statuses=unseen_statuses,
    )

def _build_race_table(
    raw: RawTables,
    year: int,
    race_by_round: dict[int, dict],
    completed_rounds: tuple[int, ...],
    race_id_by_round: dict[int, int],
    circuit_ref_to_id: dict[str, int],
) -> pd.DataFrame:
    """Construct Ergast-compatible completed race records."""

    race_rows = []

    for rr in completed_rounds:

        race = race_by_round[rr]

        circuit = race.get("Circuit", {})
        circuit_ref = circuit.get("circuitId")

        fp1 = race.get("FirstPractice", {})
        fp2 = race.get("SecondPractice", {})
        fp3 = race.get("ThirdPractice", {})

        qualifying_sched = race.get("Qualifying", {})
        sprint = race.get("Sprint", {})

        race_rows.append({
            "raceId": race_id_by_round[rr],
            "year": year,
            "round": rr,

            "circuitId": (
                circuit_ref_to_id.get(str(circuit_ref))
                if circuit_ref is not None
                else np.nan
            ),

            "name": race.get("raceName"),
            "date": race.get("date"),
            "time": race.get("time"),
            "url": race.get("url"),

            "fp1_date": fp1.get("date"),
            "fp1_time": fp1.get("time"),

            "fp2_date": fp2.get("date"),
            "fp2_time": fp2.get("time"),

            "fp3_date": fp3.get("date"),
            "fp3_time": fp3.get("time"),

            "quali_date": qualifying_sched.get("date"),
            "quali_time": qualifying_sched.get("time"),

            "sprint_date": sprint.get("date"),
            "sprint_time": sprint.get("time"),
        })

    return align_columns(
        race_rows,
        raw.races,
    )

@dataclass
class LiveSeasonMetadata:
    """Newly allocated Ergast-compatible metadata records."""

    drivers: pd.DataFrame
    constructors: pd.DataFrame
    status: pd.DataFrame


def _build_driver_table(
    raw: RawTables,
    observations: LiveSeasonObservations,
    identifiers: LiveSeasonIdentifiers,
) -> pd.DataFrame:
    """Construct metadata for newly allocated drivers."""

    driver_rows = []

    for ref in identifiers.new_driver_refs:

        meta = observations.driver_meta.get(ref, {})

        driver_rows.append({
            "driverId": identifiers.driver_ref_to_id[ref],
            "driverRef": ref,
            "number": meta.get("permanentNumber"),
            "code": meta.get("code"),
            "forename": meta.get("givenName"),
            "surname": meta.get("familyName"),
            "dob": meta.get("dateOfBirth"),
            "nationality": meta.get("nationality"),
            "url": meta.get("url"),
        })

    return align_columns(
        driver_rows,
        raw.drivers,
    )


def _build_constructor_table(
    raw: RawTables,
    observations: LiveSeasonObservations,
    identifiers: LiveSeasonIdentifiers,
) -> pd.DataFrame:
    """Construct metadata for newly allocated constructors."""

    constructor_rows = []

    for ref in identifiers.new_constructor_refs:

        meta = observations.constructor_meta.get(ref, {})

        constructor_rows.append({
            "constructorId": (
                identifiers.constructor_ref_to_id[ref]
            ),
            "constructorRef": ref,
            "name": meta.get("name"),
            "nationality": meta.get("nationality"),
            "url": meta.get("url"),
        })

    return align_columns(
        constructor_rows,
        raw.constructors,
    )


def _build_status_table(
    raw: RawTables,
    identifiers: LiveSeasonIdentifiers,
) -> pd.DataFrame:
    """Construct metadata for newly allocated statuses."""

    status_rows = []

    for status_text in identifiers.unseen_statuses:

        status_rows.append({
            "statusId": identifiers.status_text_to_id[
                status_text.casefold()
            ],
            "status": status_text,
        })

    return align_columns(
        status_rows,
        raw.status,
    )


def _build_metadata_tables(
    raw: RawTables,
    observations: LiveSeasonObservations,
    identifiers: LiveSeasonIdentifiers,
) -> LiveSeasonMetadata:
    """Construct all newly allocated metadata tables."""

    return LiveSeasonMetadata(
        drivers=_build_driver_table(
            raw,
            observations,
            identifiers,
        ),
        constructors=_build_constructor_table(
            raw,
            observations,
            identifiers,
        ),
        status=_build_status_table(
            raw,
            identifiers,
        ),
    )

def _build_results_table(
    raw: RawTables,
    observations: LiveSeasonObservations,
    identifiers: LiveSeasonIdentifiers,
    completed_rounds: tuple[int, ...],
    race_id_by_round: dict[int, int],
) -> pd.DataFrame:
    """Construct Ergast-compatible live-season race results."""

    next_result_id = (
        max_numeric_id(raw.results, "resultId") + 1
    )

    result_rows = []

    for row_number, r in enumerate(
        observations.results.itertuples(index=False)
    ):

        rr = int(r.round)

        if rr not in completed_rounds:
            continue

        position_order = finite_int(r.position)

        result_rows.append({
            "resultId": next_result_id + row_number,

            "raceId": race_id_by_round[rr],

            "driverId": identifiers.driver_ref_to_id[
                r.driverRef
            ],

            "constructorId": identifiers.constructor_ref_to_id[
                r.constructorRef
            ],

            "number": finite_int(r.number),

            "grid": finite_int(r.grid, 0),

            "position": position_order,

            "positionText": r.positionText,

            "positionOrder": position_order,

            "points": pd.to_numeric(
                r.points,
                errors="coerce",
            ),

            "laps": finite_int(r.laps, 0),

            "time": r.time,

            "milliseconds": pd.to_numeric(
                r.milliseconds,
                errors="coerce",
            ),

            "fastestLap": finite_int(r.fastestLap),

            "rank": finite_int(r.rank),

            "fastestLapTime": r.fastestLapTime,

            "fastestLapSpeed": pd.to_numeric(
                r.fastestLapSpeed,
                errors="coerce",
            ),

            "statusId": identifiers.status_text_to_id[
                str(r.status).strip().casefold()
            ],
        })

    return align_columns(
        result_rows,
        raw.results,
    )

def _build_qualifying_table(
    raw: RawTables,
    observations: LiveSeasonObservations,
    identifiers: LiveSeasonIdentifiers,
    race_id_by_round: dict[int, int],
) -> pd.DataFrame:
    """Construct Ergast-compatible live-season qualifying records."""

    next_qualify_id = (
        max_numeric_id(raw.qualifying, "qualifyId") + 1
    )

    qualifying_rows = []

    for row_number, q in enumerate(
        observations.qualifying.itertuples(index=False)
    ):

        rr = int(q.round)

        qualifying_rows.append({
            "qualifyId": next_qualify_id + row_number,

            "raceId": race_id_by_round[rr],

            "driverId": identifiers.driver_ref_to_id[
                q.driverRef
            ],

            "constructorId": identifiers.constructor_ref_to_id[
                q.constructorRef
            ],

            "number": finite_int(q.number),

            "position": finite_int(q.position),

            "q1": q.q1,

            "q2": q.q2,

            "q3": q.q3,
        })

    return align_columns(
        qualifying_rows,
        raw.qualifying,
    )

def _build_lap_table(
    raw: RawTables,
    observations: LiveSeasonObservations,
    identifiers: LiveSeasonIdentifiers,
    race_id_by_round: dict[int, int],
) -> pd.DataFrame:
    """Construct Ergast-compatible live-season lap timing records."""

    lap_rows = []

    for l in observations.laps.itertuples(index=False):

        if l.driverRef not in identifiers.driver_ref_to_id:

            raise RuntimeError(
                "Lap data contains unknown driverRef: "
                f"{l.driverRef}"
            )

        lap_rows.append({
            "raceId": race_id_by_round[
                int(l.round)
            ],

            "driverId": identifiers.driver_ref_to_id[
                l.driverRef
            ],

            "lap": finite_int(l.lap),

            "position": finite_int(l.position),

            "time": l.time,

            "milliseconds": lap_time_to_ms(l.time),
        })

    return align_columns(
        lap_rows,
        raw.laps,
    )

@dataclass
class LiveSeasonTables:
    """Converted Ergast-compatible live-season tables."""

    races: pd.DataFrame
    results: pd.DataFrame
    qualifying: pd.DataFrame
    laps: pd.DataFrame
    drivers: pd.DataFrame
    constructors: pd.DataFrame
    status: pd.DataFrame


def _append_live_tables(
    raw: RawTables,
    tables: LiveSeasonTables,
) -> None:
    """Append converted live-season tables to the raw data."""

    raw.drivers = append_unique(
        raw.drivers,
        tables.drivers,
        subset=["driverId"],
    )

    raw.constructors = append_unique(
        raw.constructors,
        tables.constructors,
        subset=["constructorId"],
    )

    raw.status = append_unique(
        raw.status,
        tables.status,
        subset=["statusId"],
    )

    raw.races = append_unique(
        raw.races,
        tables.races,
        subset=["raceId"],
    )

    raw.results = append_unique(
        raw.results,
        tables.results,
        subset=[
            "raceId",
            "driverId",
            "constructorId",
        ],
    )

    raw.qualifying = append_unique(
        raw.qualifying,
        tables.qualifying,
        subset=[
            "raceId",
            "driverId",
            "constructorId",
        ],
    )

    raw.laps = append_unique(
        raw.laps,
        tables.laps,
        subset=[
            "raceId",
            "driverId",
            "lap",
        ],
    )


def _rebuild_lookup_dictionaries(
    raw: RawTables,
) -> None:
    """Rebuild metadata lookup dictionaries after augmentation."""

    raw.driver_ref = dict(
        zip(
            pd.to_numeric(
                raw.drivers["driverId"]
            ).astype(int),
            raw.drivers["driverRef"].astype(str),
        )
    )

    raw.driver_id = dict(
        zip(
            raw.drivers["driverRef"].astype(str),
            pd.to_numeric(
                raw.drivers["driverId"]
            ).astype(int),
        )
    )

    raw.constructor_ref = dict(
        zip(
            pd.to_numeric(
                raw.constructors["constructorId"]
            ).astype(int),
            raw.constructors["constructorRef"].astype(str),
        )
    )

    raw.status_map = dict(
        zip(
            pd.to_numeric(
                raw.status["statusId"]
            ).astype(int),
            raw.status["status"].astype(str),
        )
    )

def _build_live_tables(
    raw: RawTables,
    year: int,
    observations: LiveSeasonObservations,
    identifiers: LiveSeasonIdentifiers,
    race_by_round: dict[int, dict],
    completed_rounds: tuple[int, ...],
    race_id_by_round: dict[int, int],
    circuit_ref_to_id: dict[str, int],
) -> LiveSeasonTables:
    """Construct all seven Ergast-compatible live-season tables."""

    metadata = _build_metadata_tables(
        raw,
        observations,
        identifiers,
    )

    return LiveSeasonTables(
        races=_build_race_table(
            raw,
            year,
            race_by_round,
            completed_rounds,
            race_id_by_round,
            circuit_ref_to_id,
        ),

        results=_build_results_table(
            raw,
            observations,
            identifiers,
            completed_rounds,
            race_id_by_round,
        ),

        qualifying=_build_qualifying_table(
            raw,
            observations,
            identifiers,
            race_id_by_round,
        ),

        laps=_build_lap_table(
            raw,
            observations,
            identifiers,
            race_id_by_round,
        ),

        drivers=metadata.drivers,

        constructors=metadata.constructors,

        status=metadata.status,
    )

@dataclass(frozen=True)
class MetadataBaseline:
    """Identifiers belonging to the completed-season baseline."""

    driver_ids: frozenset[int]
    constructor_ids: frozenset[int]
    status_ids: frozenset[int]


def _capture_metadata_baseline(
    raw: RawTables,
) -> MetadataBaseline:
    """Capture metadata identifiers before live metadata restoration."""

    return MetadataBaseline(
        driver_ids=frozenset(
            pd.to_numeric(
                raw.drivers["driverId"],
                errors="raise",
            ).astype(int)
        ),

        constructor_ids=frozenset(
            pd.to_numeric(
                raw.constructors["constructorId"],
                errors="raise",
            ).astype(int)
        ),

        status_ids=frozenset(
            pd.to_numeric(
                raw.status["statusId"],
                errors="raise",
            ).astype(int)
        ),
    )


def _build_cumulative_metadata(
    raw: RawTables,
    baseline: MetadataBaseline,
) -> LiveSeasonMetadata:
    """Construct all metadata additions relative to the historical baseline."""

    driver_ids = pd.to_numeric(
        raw.drivers["driverId"],
        errors="raise",
    ).astype(int)

    constructor_ids = pd.to_numeric(
        raw.constructors["constructorId"],
        errors="raise",
    ).astype(int)

    status_ids = pd.to_numeric(
        raw.status["statusId"],
        errors="raise",
    ).astype(int)

    return LiveSeasonMetadata(
        drivers=(
            raw.drivers.loc[
                ~driver_ids.isin(baseline.driver_ids)
            ]
            .copy()
            .reset_index(drop=True)
        ),

        constructors=(
            raw.constructors.loc[
                ~constructor_ids.isin(
                    baseline.constructor_ids
                )
            ]
            .copy()
            .reset_index(drop=True)
        ),

        status=(
            raw.status.loc[
                ~status_ids.isin(baseline.status_ids)
            ]
            .copy()
            .reset_index(drop=True)
        ),
    )

def _write_live_snapshot(
    tables: LiveSeasonTables,
    cumulative_metadata: LiveSeasonMetadata,
    snapshot_paths: dict[str, Path],
    *,
    cache_mode: CacheMode,
) -> None:
    """Persist converted live tables and cumulative metadata."""

    if cache_mode == CacheMode.OFFLINE:

        raise RuntimeError(
            "Cannot write live snapshots in offline mode."
        )

    snapshot_frames = {
        "races": tables.races,
        "results": tables.results,
        "qualifying": tables.qualifying,
        "laps": tables.laps,
        "drivers": cumulative_metadata.drivers,
        "constructors": cumulative_metadata.constructors,
        "status": cumulative_metadata.status,
    }

    destination_dirs = {
        snapshot_paths[name].parent
        for name in snapshot_frames
    }

    if len(destination_dirs) != 1:

        raise ValueError(
            "Live snapshot files must share a directory."
        )

    destination_dir = next(iter(destination_dirs))

    destination_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TemporaryDirectory(
        prefix=".live_snapshot_",
        dir=destination_dir,
    ) as temporary_directory:

        staging_dir = Path(temporary_directory)

        staged_paths = {}

        # Serialise every table before replacing existing files.

        for name, frame in snapshot_frames.items():

            destination = snapshot_paths[name]

            staged_path = staging_dir / destination.name

            frame.to_csv(
                staged_path,
                index=False,
            )

            staged_paths[name] = staged_path

        # Replace each destination with its completed CSV.

        for name, staged_path in staged_paths.items():

            staged_path.replace(
                snapshot_paths[name]
            )

@dataclass
class LiveSeasonCoverage:
    """Coverage reports for the augmented live season."""

    summary: pd.DataFrame
    races: pd.DataFrame
    drivers: pd.DataFrame
    constructors: pd.DataFrame


def _build_live_coverage(
    raw: RawTables,
    year: int,
) -> LiveSeasonCoverage:
    """Construct coverage reports from the combined raw tables."""

    live_races = raw.races.loc[
        pd.to_numeric(
            raw.races["year"],
            errors="coerce",
        ) == year
    ].copy()

    live_race_ids = set(
        pd.to_numeric(
            live_races["raceId"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
    )

    live_results = raw.results.loc[
        pd.to_numeric(
            raw.results["raceId"],
            errors="coerce",
        ).isin(live_race_ids)
    ].copy()

    live_qualifying = raw.qualifying.loc[
        pd.to_numeric(
            raw.qualifying["raceId"],
            errors="coerce",
        ).isin(live_race_ids)
    ].copy()

    live_laps = raw.laps.loc[
        pd.to_numeric(
            raw.laps["raceId"],
            errors="coerce",
        ).isin(live_race_ids)
    ].copy()

    # ------------------------------------------------------
    # Overall table coverage
    # ------------------------------------------------------

    event_tables = {
        "races": live_races,
        "results": live_results,
        "qualifying": live_qualifying,
        "lap_times": live_laps,
    }

    summary = pd.DataFrame([
        {
            "table": name,
            "rows_live": len(frame),
            "races_covered": frame["raceId"].nunique(),
        }
        for name, frame in event_tables.items()
    ])

    # ------------------------------------------------------
    # Race-level coverage
    # ------------------------------------------------------

    race_coverage = live_races[
        ["raceId", "round", "name", "date"]
    ].copy()

    race_coverage["has_results"] = (
        race_coverage["raceId"].isin(
            live_results["raceId"]
        )
    )

    race_coverage["has_qualifying"] = (
        race_coverage["raceId"].isin(
            live_qualifying["raceId"]
        )
    )

    race_coverage["has_laps"] = (
        race_coverage["raceId"].isin(
            live_laps["raceId"]
        )
    )

    race_coverage = (
        race_coverage
        .sort_values("round")
        .reset_index(drop=True)
    )

    # ------------------------------------------------------
    # Participating drivers
    # ------------------------------------------------------

    driver_ids = set(
        pd.to_numeric(
            live_results["driverId"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
    )

    driver_columns = [
        column
        for column in [
            "driverId",
            "driverRef",
            "forename",
            "surname",
        ]
        if column in raw.drivers.columns
    ]

    driver_coverage = (
        raw.drivers.loc[
            pd.to_numeric(
                raw.drivers["driverId"],
                errors="coerce",
            ).isin(driver_ids),
            driver_columns,
        ]
        .sort_values("driverRef")
        .reset_index(drop=True)
    )

    # ------------------------------------------------------
    # Participating constructors
    # ------------------------------------------------------

    constructor_ids = set(
        pd.to_numeric(
            live_results["constructorId"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
    )

    constructor_columns = [
        column
        for column in [
            "constructorId",
            "constructorRef",
            "name",
        ]
        if column in raw.constructors.columns
    ]

    constructor_coverage = (
        raw.constructors.loc[
            pd.to_numeric(
                raw.constructors["constructorId"],
                errors="coerce",
            ).isin(constructor_ids),
            constructor_columns,
        ]
        .sort_values("constructorRef")
        .reset_index(drop=True)
    )

    return LiveSeasonCoverage(
        summary=summary,
        races=race_coverage,
        drivers=driver_coverage,
        constructors=constructor_coverage,
    )

def _validate_live_season(
    raw: RawTables,
    tables: LiveSeasonTables,
    coverage: LiveSeasonCoverage,
    year: int,
    completed_rounds: tuple[int, ...],
    race_id_by_round: dict[int, int],
) -> None:
    """Reject structurally invalid live-season augmentation."""

    errors = []

    expected_rounds = set(completed_rounds)

    expected_race_ids = set(
        race_id_by_round.values()
    )

    # ------------------------------------------------------
    # 1. Completed-round and race identifier consistency
    # ------------------------------------------------------

    if not expected_rounds:

        errors.append(
            "No completed rounds were supplied."
        )

    if len(completed_rounds) != len(expected_rounds):

        errors.append(
            "Duplicate completed rounds."
        )

    if set(race_id_by_round) != expected_rounds:

        errors.append(
            "Race identifier mapping does not match "
            "completed rounds."
        )

    if len(expected_race_ids) != len(expected_rounds):

        errors.append(
            "Race identifier mapping is not one-to-one."
        )

    # ------------------------------------------------------
    # 2. Converted live race metadata
    # ------------------------------------------------------

    if len(tables.races) != len(expected_rounds):

        errors.append(
            "Live race metadata row count does not "
            "match completed rounds."
        )

    if tables.races["raceId"].duplicated().any():

        errors.append(
            "Duplicate live race identifiers."
        )

    if tables.races["round"].duplicated().any():

        errors.append(
            "Duplicate live race rounds."
        )

    if set(tables.races["round"]) != expected_rounds:

        errors.append(
            "Live race metadata does not match "
            "completed rounds."
        )

    if set(tables.races["raceId"]) != expected_race_ids:

        errors.append(
            "Live race metadata contains incorrect "
            "race identifiers."
        )

    if not tables.races["year"].eq(year).all():

        errors.append(
            "Live race metadata contains incorrect years."
        )

    for row in tables.races.itertuples(index=False):

        if race_id_by_round.get(row.round) != row.raceId:

            errors.append(
                f"Incorrect race identifier for round "
                f"{row.round}."
            )

    # ------------------------------------------------------
    # 3. Combined race metadata
    # ------------------------------------------------------

    combined_live_races = raw.races.loc[
        raw.races["year"] == year
    ]

    if set(combined_live_races["raceId"]) != expected_race_ids:

        errors.append(
            "Combined live race identifiers do not match "
            "completed races."
        )

    if len(combined_live_races) != len(expected_rounds):

        errors.append(
            "Combined live race count does not match "
            "completed rounds."
        )

    historical_race_ids = set(
        raw.races.loc[
            raw.races["year"] < year,
            "raceId",
        ]
    )

    if expected_race_ids & historical_race_ids:

        errors.append(
            "Live race identifiers collide with "
            "historical race identifiers."
        )

    # ------------------------------------------------------
    # 4. Exact observation coverage and duplicate keys
    # ------------------------------------------------------

    observation_keys = {
        "results": [
            "raceId",
            "driverId",
            "constructorId",
        ],

        "qualifying": [
            "raceId",
            "driverId",
            "constructorId",
        ],

        "laps": [
            "raceId",
            "driverId",
            "lap",
        ],
    }

    for name, keys in observation_keys.items():

        frame = getattr(tables, name)

        actual_race_ids = set(frame["raceId"])

        missing_races = (
            expected_race_ids - actual_race_ids
        )

        unexpected_races = (
            actual_race_ids - expected_race_ids
        )

        if missing_races:

            errors.append(
                f"{name}: missing completed races "
                f"{sorted(missing_races)}."
            )

        if unexpected_races:

            errors.append(
                f"{name}: unexpected race identifiers "
                f"{sorted(unexpected_races, key=str)}."
            )

        if frame[keys].isna().any().any():

            errors.append(
                f"{name}: missing observation keys."
            )

        duplicates = frame.duplicated(
            subset=keys
        ).sum()

        if duplicates:

            errors.append(
                f"{name}: {duplicates} duplicate "
                "observation keys."
            )

        combined = getattr(raw, name)

        combined_live = combined.loc[
            combined["raceId"].isin(expected_race_ids)
        ]

        if set(combined_live["raceId"]) != expected_race_ids:

            errors.append(
                f"{name}: incomplete combined "
                "live race coverage."
            )

        if len(combined_live) != len(frame):

            errors.append(
                f"{name}: combined live row count "
                "differs from converted table."
            )

        if combined_live.duplicated(subset=keys).any():

            errors.append(
                f"{name}: duplicate combined live "
                "observation keys."
            )

    # ------------------------------------------------------
    # 5. Metadata identifier integrity
    # ------------------------------------------------------

    metadata_keys = {
        "drivers": "driverId",
        "constructors": "constructorId",
        "status": "statusId",
    }

    valid_identifiers = {
        "raceId": set(raw.races["raceId"]),
    }

    for name, key in metadata_keys.items():

        frame = getattr(raw, name)

        if frame[key].isna().any():

            errors.append(
                f"{name}: missing metadata identifiers."
            )

        if frame[key].duplicated().any():

            errors.append(
                f"{name}: duplicate metadata identifiers."
            )

        valid_identifiers[key] = set(frame[key])

    # ------------------------------------------------------
    # 6. Observation referential integrity
    # ------------------------------------------------------

    for name in observation_keys:

        frame = getattr(tables, name)

        for column, valid_ids in valid_identifiers.items():

            if column not in frame.columns:
                continue

            if frame[column].isna().any():

                errors.append(
                    f"{name}: missing {column} values."
                )

            unknown_ids = (
                set(frame[column].dropna()) - valid_ids
            )

            if unknown_ids:

                errors.append(
                    f"{name}: unmapped {column} values "
                    f"{sorted(unknown_ids, key=str)}."
                )

    # ------------------------------------------------------
    # 7. Race-level coverage report
    # ------------------------------------------------------

    if set(coverage.races["raceId"]) != expected_race_ids:

        errors.append(
            "Coverage report does not match "
            "completed race identifiers."
        )

    coverage_columns = [
        "has_results",
        "has_qualifying",
        "has_laps",
    ]

    for column in coverage_columns:

        incomplete = coverage.races.loc[
            ~coverage.races[column],
            "raceId",
        ].tolist()

        if incomplete:

            errors.append(
                f"Incomplete {column} coverage for "
                f"race identifiers {incomplete}."
            )

    # ------------------------------------------------------
    # 8. Final validation gate
    # ------------------------------------------------------

    if errors:

        details = "\n".join(
            f"  - {error}"
            for error in errors
        )

        raise RuntimeError(
            f"Live-season validation failed for {year}:\n"
            f"{details}"
        )

def augment_live_season(
    raw: RawTables,
    cfg: Config,
    client: JolpicaClient,
    *,
    refresh: bool = False,
    write_snapshot: bool = False,
    previous_result: LiveSeasonResult | None = None,
) -> LiveSeasonResult:
    """
    Augment completed-season raw tables with live-season data.

    The live year is determined by cfg.ceiling_year.

    Existing raw tables are modified only after successful
    construction, validation and optional snapshot persistence.

    For repeated augmentation of an already augmented RawTables
    object, supply the previous LiveSeasonResult to preserve
    the original metadata baseline and race identifiers.
    """

    year = int(cfg.ceiling_year)

    # ------------------------------------------------------
    # 1. Validate configuration and cache policy
    # ------------------------------------------------------

    if client.mode == CacheMode.OFFLINE and write_snapshot:

        raise RuntimeError(
            "Cannot write live snapshots in offline mode."
        )

    raw_years = pd.to_numeric(
        raw.races["year"],
        errors="raise",
    )

    if raw_years.empty:

        raise ValueError(
            "Cannot augment an empty historical races table."
        )

    if raw_years.gt(year).any():

        raise ValueError(
            "Raw tables contain races beyond the live year."
        )

    if not raw_years.lt(year).any():

        raise ValueError(
            "No historical races precede the live year."
        )

    already_augmented = raw_years.eq(year).any()

    if already_augmented and previous_result is None:

        raise ValueError(
            "Raw tables already contain live-season races. "
            "Supply previous_result to preserve the original "
            "metadata baseline."
        )

    if previous_result is not None:

        if previous_result.year != year:

            raise ValueError(
                "Previous augmentation result belongs "
                "to a different live year."
            )

        if not already_augmented:

            raise ValueError(
                "previous_result requires an already "
                "augmented RawTables object."
            )

        existing_live_races = raw.races.loc[
            raw_years.eq(year)
        ]

        existing_mapping = dict(
            zip(
                existing_live_races["round"].astype(int),
                existing_live_races["raceId"].astype(int),
            )
        )

        if existing_mapping != previous_result.race_id_by_round:

            raise ValueError(
                "Previous augmentation result does not "
                "match the existing live race identifiers."
            )

    # ------------------------------------------------------
    # 2. Prepare working tables and metadata baseline
    # ------------------------------------------------------

    working_raw = deepcopy(raw)

    snapshot_paths = _snapshot_paths(
        client.cache_dir,
        year,
    )

    if previous_result is None:

        baseline = _capture_metadata_baseline(
            working_raw
        )

    else:

        baseline = previous_result.metadata_baseline

        current_metadata = _capture_metadata_baseline(
            working_raw
        )

        if not (
            baseline.driver_ids.issubset(
                current_metadata.driver_ids
            )
            and baseline.constructor_ids.issubset(
                current_metadata.constructor_ids
            )
            and baseline.status_ids.issubset(
                current_metadata.status_ids
            )
        ):

            raise ValueError(
                "Historical metadata baseline is not "
                "contained in the supplied raw tables."
            )

    _remove_live_event_rows(
        working_raw,
        year,
    )

    _restore_prior_metadata(
        working_raw,
        snapshot_paths,
    )

    # ------------------------------------------------------
    # 3. Retrieve season pages and discover completed races
    # ------------------------------------------------------

    pages = _retrieve_season_pages(
        client,
        year,
        refresh=refresh,
    )

    race_by_round = _build_schedule_lookup(
        pages.race_pages
    )

    completed_rounds = _discover_completed_rounds(
        pages.result_pages,
        race_by_round,
    )

    # Protect against regression relative to a persisted
    # live snapshot, including fresh historical reconstruction.

    persisted_races_path = snapshot_paths["races"]

    if persisted_races_path.exists():

        persisted_races = pd.read_csv(
        persisted_races_path
    )

    if not persisted_races.empty:

        persisted_rounds = set(
            pd.to_numeric(
                persisted_races["round"],
                errors="raise",
            ).astype(int)
        )

        missing_rounds = (
            persisted_rounds - set(completed_rounds)
        )

        if missing_rounds:

            raise RuntimeError(
                "Previously persisted completed rounds "
                "are missing from the updated results: "
                f"{sorted(missing_rounds)}"
            )

    # ------------------------------------------------------
    # 4. Retrieve lap timing pages
    # ------------------------------------------------------

    lap_pages = _retrieve_lap_pages(
        client,
        year,
        completed_rounds,
        refresh=refresh,
    )

    # ------------------------------------------------------
    # 5. Construct intermediate API observations
    # ------------------------------------------------------

    observations = _build_api_observations(
        pages,
        lap_pages,
        completed_rounds,
    )

    # ------------------------------------------------------
    # 6. Allocate race identifiers
    # ------------------------------------------------------

    race_id_by_round = _allocate_race_ids(
        working_raw,
        completed_rounds,
        snapshot_paths,
    )

    if previous_result is not None:

        previous_mapping = (
            previous_result.race_id_by_round
        )

        if not set(previous_mapping).issubset(
            completed_rounds
        ):

            raise RuntimeError(
                "Previously completed rounds are missing "
                "from the updated results."
            )

        # In-memory identifiers take precedence over
        # newly generated identifiers for existing rounds.

        historical_ids = set(
            working_raw.races["raceId"].astype(int)
        )

        used_ids = (
            historical_ids
            | set(previous_mapping.values())
        )

        next_id = max(
            used_ids
            | set(race_id_by_round.values()),
            default=0,
        ) + 1

        for rr in completed_rounds:

            if rr in previous_mapping:

                race_id_by_round[rr] = (
                    previous_mapping[rr]
                )

                continue

            candidate_id = race_id_by_round[rr]

            if candidate_id in used_ids:

                candidate_id = next_id

                next_id += 1

            race_id_by_round[rr] = candidate_id

            used_ids.add(candidate_id)

    # ------------------------------------------------------
    # 7. Allocate metadata identifiers and resolve circuits
    # ------------------------------------------------------

    identifiers = _allocate_metadata_ids(
        working_raw,
        observations,
    )

    circuit_ref_to_id, unknown_circuit_refs = (
        _build_circuit_lookup(
            cfg,
            race_by_round,
            completed_rounds,
        )
    )

    # ------------------------------------------------------
    # 8. Construct all seven converted live tables
    # ------------------------------------------------------

    tables = _build_live_tables(
        working_raw,
        year,
        observations,
        identifiers,
        race_by_round,
        completed_rounds,
        race_id_by_round,
        circuit_ref_to_id,
    )

    # ------------------------------------------------------
    # 9. Integrate tables and rebuild lookup dictionaries
    # ------------------------------------------------------

    _append_live_tables(
        working_raw,
        tables,
    )

    _rebuild_lookup_dictionaries(
        working_raw
    )

    # ------------------------------------------------------
    # 10. Construct coverage and validate
    # ------------------------------------------------------

    coverage = _build_live_coverage(
        working_raw,
        year,
    )

    _validate_live_season(
        working_raw,
        tables,
        coverage,
        year,
        completed_rounds,
        race_id_by_round,
    )

    # ------------------------------------------------------
    # 11. Construct cumulative metadata
    # ------------------------------------------------------

    cumulative_metadata = _build_cumulative_metadata(
        working_raw,
        baseline,
    )

    # ------------------------------------------------------
    # 12. Construct the full scheduled season
    # ------------------------------------------------------

    completed_set = set(completed_rounds)

    schedule_rows = []

    for rr, race in sorted(race_by_round.items()):

        schedule_rows.append({
            "year": year,
            "round": rr,
            "name": race.get("raceName"),
            "date": race.get("date"),
            "time": race.get("time"),
            "circuitRef": (
                race.get("Circuit", {}).get("circuitId")
            ),
            "completed": rr in completed_set,
            "raceId": race_id_by_round.get(rr),
        })

    schedule = pd.DataFrame(schedule_rows)

    schedule["raceId"] = (
        schedule["raceId"].astype("Int64")
    )

    result = LiveSeasonResult(
        year=year,
        schedule=schedule,
        completed_rounds=completed_rounds,
        coverage=coverage,
        metadata_baseline=baseline,
        race_id_by_round=dict(race_id_by_round),
        unknown_circuit_refs=tuple(
            sorted(unknown_circuit_refs)
        ),
    )

    # ------------------------------------------------------
    # 13. Report non-fatal circuit metadata deficiencies
    # ------------------------------------------------------

    if result.unknown_circuit_refs:

        warnings.warn(
            "Unknown live circuit references: "
            + ", ".join(result.unknown_circuit_refs),
            RuntimeWarning,
            stacklevel=2,
        )

    # ------------------------------------------------------
    # 14. Optionally persist validated snapshots
    # ------------------------------------------------------

    if write_snapshot:

        _write_live_snapshot(
            tables,
            cumulative_metadata,
            snapshot_paths,
            cache_mode=client.mode,
        )

    # ------------------------------------------------------
    # 15. Commit the validated working tables
    # ------------------------------------------------------

    for field in fields(RawTables):

        setattr(
            raw,
            field.name,
            getattr(working_raw, field.name),
        )

    return result