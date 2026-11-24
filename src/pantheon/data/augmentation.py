"""Completed 2025 season augmentation, extracted from production Stage 2B."""

from pathlib import Path
import logging

import numpy as np
import pandas as pd

from pantheon.config import Config
from pantheon.data.ergast import RawTables
from pantheon.data.jolpica import CacheMode, JolpicaClient
from pantheon.data.transforms import (
    finite_int, lap_time_to_ms, max_numeric_id, align_columns, append_unique,
)

LOGGER = logging.getLogger(__name__)
JOLPICA_YEAR = 2025

SNAPSHOT_NAMES = {
    "races": "races_2025.csv",
    "results": "results_2025.csv",
    "qualifying": "qualifying_2025.csv",
    "laps": "lap_times_2025.csv",
    "drivers": "new_drivers_2025.csv",
    "constructors": "new_constructors_2025.csv",
    "status": "new_status_2025.csv",
}


def augment_2025(
    raw: RawTables,
    cfg: Config,
    client: JolpicaClient,
    *,
    use_snapshot: bool = True,
    write_snapshot: bool = False,
    refresh: bool = False,
) -> pd.DataFrame:
    """Append 2025 in place and return the original coverage audit.

    Use a fresh historical RawTables object. The Miami correction is separate.
    Offline clients cannot write derived snapshots or refresh JSON pages.
    """
    if (pd.to_numeric(raw.races["year"], errors="coerce") >= 2025).any():
        raise ValueError("2025 augmentation requires a pre-2025 race table.")
    if write_snapshot and client.mode == CacheMode.OFFLINE:
        raise ValueError("Offline augmentation cannot write snapshots.")
    TABLE_CACHE_DIR = client.cache_dir / "ergast_compatible"
    SNAPSHOT_PATHS = {key: TABLE_CACHE_DIR / name for key, name in SNAPSHOT_NAMES.items()}
    FORCE_REFRESH_2025 = refresh or not use_snapshot
    def jolpica_pages(endpoint):
        return client.pages(endpoint, mode=CacheMode.REFRESH if refresh else None)

    have_snapshot = all(path.exists() for path in SNAPSHOT_PATHS.values())


    if have_snapshot and not FORCE_REFRESH_2025:

        print("Loading cached Ergast-compatible " "2025 snapshot.")

        new_races = pd.read_csv(SNAPSHOT_PATHS["races"])

        new_results = pd.read_csv(SNAPSHOT_PATHS["results"])

        new_qualifying = pd.read_csv(SNAPSHOT_PATHS["qualifying"])

        new_laps = pd.read_csv(SNAPSHOT_PATHS["laps"])

        new_drivers = pd.read_csv(SNAPSHOT_PATHS["drivers"])

        new_constructors = pd.read_csv(SNAPSHOT_PATHS["constructors"])

        new_status = pd.read_csv(SNAPSHOT_PATHS["status"])


    else:

        # ======================================================
        # 2025 RACE SCHEDULE
        # ======================================================

        print("Downloading 2025 race schedule...")

        race_pages = jolpica_pages(f"{JOLPICA_YEAR}/races")

        api_races = []

        for page in race_pages:

            api_races.extend(
                page["MRData"]["RaceTable"].get(
                    "Races",
                    [],
                )
            )

        race_by_round = {}

        for race in api_races:

            rr = finite_int(race.get("round"))

            if rr is not None:

                race_by_round[rr] = race

        rounds = sorted(race_by_round)

        if not rounds:

            raise RuntimeError("Jolpica returned no 2025 races.")

        print(
            "2025 rounds returned:",
            len(rounds),
        )

        # ======================================================
        # LOCAL RACE IDs
        # ======================================================

        next_race_id = (
            max_numeric_id(
                raw.races,
                "raceId",
            )
            + 1
        )

        race_id_by_round = {rr: next_race_id + i for i, rr in enumerate(rounds)}

        # ======================================================
        # CIRCUIT IDs
        # ======================================================

        circuit_ref_to_id = {}

        circuits_path = Path(cfg.data_dir) / "circuits.csv"

        if circuits_path.exists():

            circuits_local = pd.read_csv(circuits_path)

            if {
                "circuitId",
                "circuitRef",
            }.issubset(circuits_local.columns):

                circuit_ref_to_id = {
                    str(ref): int(cid)
                    for cid, ref in zip(
                        circuits_local["circuitId"],
                        circuits_local["circuitRef"],
                    )
                }

        # ======================================================
        # 2025 RESULTS
        # ======================================================

        print("Downloading 2025 race results...")

        result_pages = jolpica_pages(f"{JOLPICA_YEAR}/results")

        api_results = []

        driver_meta = {}

        constructor_meta = {}

        def remember_driver(
            driver,
        ):

            if not driver:

                return

            ref = driver.get("driverId")

            if ref:

                driver_meta[str(ref)] = driver

        def remember_constructor(
            constructor,
        ):

            if not constructor:

                return

            ref = constructor.get("constructorId")

            if ref:

                constructor_meta[str(ref)] = constructor

        for page in result_pages:

            races_here = page["MRData"]["RaceTable"].get(
                "Races",
                [],
            )

            for race in races_here:

                rr = finite_int(race.get("round"))

                if rr not in (race_id_by_round):

                    continue

                for result in race.get(
                    "Results",
                    [],
                ):

                    driver = result.get(
                        "Driver",
                        {},
                    )

                    constructor = result.get(
                        "Constructor",
                        {},
                    )

                    remember_driver(driver)

                    remember_constructor(constructor)

                    api_results.append(
                        {
                            "round": rr,
                            "driverRef": str(driver.get("driverId")),
                            "constructorRef": str(constructor.get("constructorId")),
                            "number": result.get("number"),
                            "position": result.get("position"),
                            "positionText": result.get("positionText"),
                            "points": result.get("points"),
                            "grid": result.get("grid"),
                            "laps": result.get("laps"),
                            "status": result.get(
                                "status",
                                "",
                            ),
                            "time": (
                                result.get(
                                    "Time",
                                    {},
                                ).get("time")
                            ),
                            "milliseconds": (
                                result.get(
                                    "Time",
                                    {},
                                ).get("millis")
                            ),
                            "fastestLap": (
                                result.get(
                                    "FastestLap",
                                    {},
                                ).get("lap")
                            ),
                            "rank": (
                                result.get(
                                    "FastestLap",
                                    {},
                                ).get("rank")
                            ),
                            "fastestLapTime": (
                                result.get(
                                    "FastestLap",
                                    {},
                                )
                                .get(
                                    "Time",
                                    {},
                                )
                                .get("time")
                            ),
                            "fastestLapSpeed": (
                                result.get(
                                    "FastestLap",
                                    {},
                                )
                                .get(
                                    "AverageSpeed",
                                    {},
                                )
                                .get("speed")
                            ),
                        }
                    )

        api_results = (
            pd.DataFrame(api_results)
            .drop_duplicates(
                subset=[
                    "round",
                    "driverRef",
                ],
                keep="last",
            )
            .reset_index(drop=True)
        )

        # ======================================================
        # 2025 QUALIFYING
        # ======================================================

        print("Downloading 2025 qualifying...")

        qualifying_pages = jolpica_pages(f"{JOLPICA_YEAR}/qualifying")

        api_qualifying = []

        for page in qualifying_pages:

            races_here = page["MRData"]["RaceTable"].get(
                "Races",
                [],
            )

            for race in races_here:

                rr = finite_int(race.get("round"))

                if rr not in (race_id_by_round):

                    continue

                for result in race.get(
                    "QualifyingResults",
                    [],
                ):

                    driver = result.get(
                        "Driver",
                        {},
                    )

                    constructor = result.get(
                        "Constructor",
                        {},
                    )

                    remember_driver(driver)

                    remember_constructor(constructor)

                    api_qualifying.append(
                        {
                            "round": rr,
                            "driverRef": str(driver.get("driverId")),
                            "constructorRef": str(constructor.get("constructorId")),
                            "number": result.get("number"),
                            "position": result.get("position"),
                            "q1": result.get("Q1"),
                            "q2": result.get("Q2"),
                            "q3": result.get("Q3"),
                        }
                    )

        api_qualifying = (
            pd.DataFrame(api_qualifying)
            .drop_duplicates(
                subset=[
                    "round",
                    "driverRef",
                ],
                keep="last",
            )
            .reset_index(drop=True)
        )

        # ======================================================
        # 2025 LAP TIMES
        # ======================================================

        print("Downloading 2025 race lap timing...")

        api_laps = []

        for i, rr in enumerate(
            rounds,
            start=1,
        ):

            race_name = race_by_round[rr].get(
                "raceName",
                f"Round {rr}",
            )

            print(f"  [{i:02d}/{len(rounds):02d}] " f"Round {rr}: {race_name}")

            lap_pages = jolpica_pages(f"{JOLPICA_YEAR}/{rr}/laps")

            for page in lap_pages:

                races_here = page["MRData"]["RaceTable"].get(
                    "Races",
                    [],
                )

                for race in races_here:

                    for lap_object in race.get(
                        "Laps",
                        [],
                    ):

                        lap_number = finite_int(lap_object.get("number"))

                        for timing in lap_object.get(
                            "Timings",
                            [],
                        ):

                            driver_ref = str(timing.get("driverId"))

                            api_laps.append(
                                {
                                    "round": rr,
                                    "lap": lap_number,
                                    "driverRef": driver_ref,
                                    "position": timing.get("position"),
                                    "time": timing.get("time"),
                                }
                            )

        api_laps = (
            pd.DataFrame(api_laps)
            .drop_duplicates(
                subset=[
                    "round",
                    "lap",
                    "driverRef",
                ],
                keep="last",
            )
            .reset_index(drop=True)
        )

        # ======================================================
        # EXISTING DRIVER IDS
        # ======================================================

        existing_driver_ref_to_id = {
            str(ref): int(driver_id)
            for driver_id, ref in zip(
                raw.drivers["driverId"],
                raw.drivers["driverRef"],
            )
        }

        # ======================================================
        # EXISTING CONSTRUCTOR IDS
        # ======================================================

        if not {
            "constructorId",
            "constructorRef",
        }.issubset(raw.constructors.columns):

            raise RuntimeError(
                "constructors.csv with constructorRef is "
                "required to bridge 2024 -> 2025 constructor "
                "identities safely."
            )

        existing_constructor_ref_to_id = {
            str(ref): int(constructor_id)
            for constructor_id, ref in zip(
                raw.constructors["constructorId"],
                raw.constructors["constructorRef"],
            )
        }

        # ======================================================
        # ALL 2025 DRIVER REFS
        # ======================================================

        api_driver_refs = set(api_results["driverRef"].dropna())

        api_driver_refs.update(api_qualifying["driverRef"].dropna())

        api_driver_refs.update(api_laps["driverRef"].dropna())

        # ======================================================
        # ALL 2025 CONSTRUCTOR REFS
        # ======================================================

        api_constructor_refs = set(api_results["constructorRef"].dropna())

        api_constructor_refs.update(api_qualifying["constructorRef"].dropna())

        # ======================================================
        # CONSTRUCTOR CONTINUITY
        # ======================================================

        unknown_constructor_refs = sorted(
            api_constructor_refs - set(existing_constructor_ref_to_id)
        )

        print(
            "\n2025 constructor refs:",
            sorted(api_constructor_refs),
        )

        print(
            "Constructor refs not present in " "the 2024 archive:",
            unknown_constructor_refs,
        )

        if unknown_constructor_refs:

            raise RuntimeError(
                "Constructor identity mismatch detected. "
                "Do NOT continue to Stage 3. "
                "Paste the constructor-ref output here."
            )

        constructor_ref_to_id = existing_constructor_ref_to_id.copy()

        # ======================================================
        # NEW DRIVERS
        # ======================================================

        driver_ref_to_id = existing_driver_ref_to_id.copy()

        new_driver_refs = sorted(api_driver_refs - set(existing_driver_ref_to_id))

        next_driver_id = (
            max_numeric_id(
                raw.drivers,
                "driverId",
            )
            + 1
        )

        for i, ref in enumerate(new_driver_refs):

            driver_ref_to_id[ref] = next_driver_id + i

        print(
            "\nNew 2025 driver refs:",
            new_driver_refs,
        )

        # ======================================================
        # STATUS IDS
        # ======================================================

        existing_status_text_to_id = {
            str(status).strip().casefold(): int(status_id)
            for status_id, status in zip(
                raw.status["statusId"],
                raw.status["status"],
            )
        }

        status_text_to_id = existing_status_text_to_id.copy()

        statuses_2025 = sorted(
            {str(x).strip() for x in api_results["status"].dropna() if str(x).strip()}
        )

        unseen_statuses = [
            status_text
            for status_text in statuses_2025
            if (status_text.casefold() not in status_text_to_id)
        ]

        next_status_id = (
            max_numeric_id(
                raw.status,
                "statusId",
            )
            + 1
        )

        for i, status_text in enumerate(unseen_statuses):

            status_text_to_id[status_text.casefold()] = next_status_id + i

        # ======================================================
        # RACES TABLE
        # ======================================================

        race_rows = []

        for rr in rounds:

            race = race_by_round[rr]

            circuit = race.get(
                "Circuit",
                {},
            )

            circuit_ref = circuit.get("circuitId")

            fp1 = race.get(
                "FirstPractice",
                {},
            )

            fp2 = race.get(
                "SecondPractice",
                {},
            )

            fp3 = race.get(
                "ThirdPractice",
                {},
            )

            qualifying_sched = race.get(
                "Qualifying",
                {},
            )

            sprint = race.get(
                "Sprint",
                {},
            )

            race_rows.append(
                {
                    "raceId": race_id_by_round[rr],
                    "year": JOLPICA_YEAR,
                    "round": rr,
                    "circuitId": (
                        circuit_ref_to_id.get(str(circuit_ref))
                        if (circuit_ref is not None)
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
                }
            )

        new_races = align_columns(
            race_rows,
            raw.races,
        )

        # ======================================================
        # NEW DRIVER TABLE
        # ======================================================

        driver_rows = []

        for ref in new_driver_refs:

            meta = driver_meta.get(
                ref,
                {},
            )

            driver_rows.append(
                {
                    "driverId": driver_ref_to_id[ref],
                    "driverRef": ref,
                    "number": meta.get("permanentNumber"),
                    "code": meta.get("code"),
                    "forename": meta.get("givenName"),
                    "surname": meta.get("familyName"),
                    "dob": meta.get("dateOfBirth"),
                    "nationality": meta.get("nationality"),
                    "url": meta.get("url"),
                }
            )

        new_drivers = align_columns(
            driver_rows,
            raw.drivers,
        )

        # No new constructor identity is expected for 2025.
        new_constructors = align_columns(
            [],
            raw.constructors,
        )

        # ======================================================
        # NEW STATUS TABLE
        # ======================================================

        status_rows = []

        for status_text in unseen_statuses:

            status_rows.append(
                {
                    "statusId": status_text_to_id[status_text.casefold()],
                    "status": status_text,
                }
            )

        new_status = align_columns(
            status_rows,
            raw.status,
        )

        # ======================================================
        # RESULTS TABLE
        # ======================================================

        next_result_id = (
            max_numeric_id(
                raw.results,
                "resultId",
            )
            + 1
        )

        result_rows = []

        for row_number, r in enumerate(api_results.itertuples(index=False)):

            rr = int(r.round)

            position_order = finite_int(r.position)

            result_rows.append(
                {
                    "resultId": next_result_id + row_number,
                    "raceId": race_id_by_round[rr],
                    "driverId": driver_ref_to_id[r.driverRef],
                    "constructorId": constructor_ref_to_id[r.constructorRef],
                    "number": finite_int(r.number),
                    "grid": finite_int(
                        r.grid,
                        0,
                    ),
                    "position": position_order,
                    "positionText": r.positionText,
                    "positionOrder": position_order,
                    "points": pd.to_numeric(
                        r.points,
                        errors="coerce",
                    ),
                    "laps": finite_int(
                        r.laps,
                        0,
                    ),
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
                    "statusId": status_text_to_id[str(r.status).strip().casefold()],
                }
            )

        new_results = align_columns(
            result_rows,
            raw.results,
        )

        # ======================================================
        # QUALIFYING TABLE
        # ======================================================

        next_qualify_id = (
            max_numeric_id(
                raw.qualifying,
                "qualifyId",
            )
            + 1
        )

        qualifying_rows = []

        for row_number, q in enumerate(api_qualifying.itertuples(index=False)):

            qualifying_rows.append(
                {
                    "qualifyId": next_qualify_id + row_number,
                    "raceId": race_id_by_round[int(q.round)],
                    "driverId": driver_ref_to_id[q.driverRef],
                    "constructorId": constructor_ref_to_id[q.constructorRef],
                    "number": finite_int(q.number),
                    "position": finite_int(q.position),
                    "q1": q.q1,
                    "q2": q.q2,
                    "q3": q.q3,
                }
            )

        new_qualifying = align_columns(
            qualifying_rows,
            raw.qualifying,
        )

        # ======================================================
        # LAP TIMES TABLE
        # ======================================================

        lap_rows = []

        for l in api_laps.itertuples(index=False):

            if l.driverRef not in driver_ref_to_id:

                raise RuntimeError("Lap data contains unknown driverRef: " f"{l.driverRef}")

            lap_rows.append(
                {
                    "raceId": race_id_by_round[int(l.round)],
                    "driverId": driver_ref_to_id[l.driverRef],
                    "lap": finite_int(l.lap),
                    "position": finite_int(l.position),
                    "time": l.time,
                    "milliseconds": lap_time_to_ms(l.time),
                }
            )

        new_laps = align_columns(
            lap_rows,
            raw.laps,
        )

        # ======================================================
        # NORMALISE JSON REPRESENTATIONS TO CSV CONVENTIONS
        # ======================================================

        # Match the numeric driver numbers inferred by read_csv.
        new_drivers["number"] = pd.to_numeric(
            new_drivers["number"],
            errors="raise",
        )

        # Match the missing-value representation inferred by
        # read_csv when loading the converted season snapshots.
        new_results["time"] = new_results["time"].replace(
            "", np.nan
        )

        for column in ["q1", "q2", "q3"]:
            new_qualifying[column] = (
                new_qualifying[column].replace("", np.nan)
            )

    raw.drivers = append_unique(
        raw.drivers,
        new_drivers,
        subset=["driverId"],
    )


    raw.constructors = append_unique(
        raw.constructors,
        new_constructors,
        subset=["constructorId"],
    )


    raw.status = append_unique(
        raw.status,
        new_status,
        subset=["statusId"],
    )


    raw.races = append_unique(
        raw.races,
        new_races,
        subset=["raceId"],
    )


    raw.results = append_unique(
        raw.results,
        new_results,
        subset=[
            "raceId",
            "driverId",
            "constructorId",
        ],
    )


    raw.qualifying = append_unique(
        raw.qualifying,
        new_qualifying,
        subset=[
            "raceId",
            "driverId",
            "constructorId",
        ],
    )


    raw.laps = append_unique(
        raw.laps,
        new_laps,
        subset=[
            "raceId",
            "driverId",
            "lap",
        ],
    )


    # ==========================================================
    # REBUILD RAW LOOKUP DICTIONARIES
    # ==========================================================

    raw.driver_ref = dict(
        zip(
            pd.to_numeric(raw.drivers["driverId"]).astype(int),
            raw.drivers["driverRef"].astype(str),
        )
    )


    raw.driver_id = dict(
        zip(
            raw.drivers["driverRef"].astype(str),
            pd.to_numeric(raw.drivers["driverId"]).astype(int),
        )
    )


    raw.constructor_ref = dict(
        zip(
            pd.to_numeric(raw.constructors["constructorId"]).astype(int),
            raw.constructors["constructorRef"].astype(str),
        )
    )


    raw.status_map = dict(
        zip(
            pd.to_numeric(raw.status["statusId"]).astype(int),
            raw.status["status"].astype(str),
        )
    )


    # ==========================================================
    # FINAL 2025 COVERAGE AUDIT
    # ==========================================================

    races_augmented_2025 = raw.races[
        pd.to_numeric(
            raw.races["year"],
            errors="coerce",
        )
        == JOLPICA_YEAR
    ].copy()


    race_ids_augmented_2025 = set(
        pd.to_numeric(
            races_augmented_2025["raceId"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
    )


    results_augmented_2025 = raw.results[
        pd.to_numeric(
            raw.results["raceId"],
            errors="coerce",
        ).isin(race_ids_augmented_2025)
    ]


    qualifying_augmented_2025 = raw.qualifying[
        pd.to_numeric(
            raw.qualifying["raceId"],
            errors="coerce",
        ).isin(race_ids_augmented_2025)
    ]


    laps_augmented_2025 = raw.laps[
        pd.to_numeric(
            raw.laps["raceId"],
            errors="coerce",
        ).isin(race_ids_augmented_2025)
    ]


    coverage_2025 = pd.DataFrame(
        {
            "table": [
                "races",
                "results",
                "qualifying",
                "lap_times",
            ],
            "rows_2025": [
                len(races_augmented_2025),
                len(results_augmented_2025),
                len(qualifying_augmented_2025),
                len(laps_augmented_2025),
            ],
            "races_covered": [
                races_augmented_2025["raceId"].nunique(),
                results_augmented_2025["raceId"].nunique(),
                qualifying_augmented_2025["raceId"].nunique(),
                laps_augmented_2025["raceId"].nunique(),
            ],
        }
    )


    race_coverage = races_augmented_2025[
        [
            "raceId",
            "round",
            "name",
        ]
    ].copy()


    race_coverage["has_results"] = race_coverage["raceId"].isin(results_augmented_2025["raceId"])


    race_coverage["has_qualifying"] = race_coverage["raceId"].isin(
        qualifying_augmented_2025["raceId"]
    )


    race_coverage["has_laps"] = race_coverage["raceId"].isin(laps_augmented_2025["raceId"])


    expected_races = races_augmented_2025["raceId"].nunique()


    for label, frame in [
        (
            "results",
            results_augmented_2025,
        ),
        (
            "qualifying",
            qualifying_augmented_2025,
        ),
        (
            "lap_times",
            laps_augmented_2025,
        ),
    ]:

        n_covered = frame["raceId"].nunique()

        if n_covered != expected_races:

            raise RuntimeError(
                f"2025 {label} covers "
                f"{n_covered}/{expected_races} races. "
                "Do NOT continue to Stage 3."
            )


    if not (
        race_coverage[
            [
                "has_results",
                "has_qualifying",
                "has_laps",
            ]
        ]
        .all()
        .all()
    ):

        raise RuntimeError("At least one 2025 race is missing " "results/qualifying/lap coverage.")



    if write_snapshot and (not have_snapshot or FORCE_REFRESH_2025):
        TABLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_frames = {
            "races": new_races, "results": new_results,
            "qualifying": new_qualifying, "laps": new_laps,
            "drivers": new_drivers, "constructors": new_constructors,
            "status": new_status,
        }
        for name, frame in snapshot_frames.items():
            frame.to_csv(SNAPSHOT_PATHS[name], index=False)
    return coverage_2025
