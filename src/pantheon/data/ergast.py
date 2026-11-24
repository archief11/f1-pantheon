
"""Historical Ergast data ingestion."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pantheon.config import Config


@dataclass
class RawTables:
    """Raw Formula 1 data tables and identifier lookup dictionaries."""

    races: pd.DataFrame
    drivers: pd.DataFrame
    results: pd.DataFrame
    laps: pd.DataFrame
    qualifying: pd.DataFrame
    constructors: pd.DataFrame
    status: pd.DataFrame

    driver_ref: dict
    driver_id: dict
    constructor_ref: dict
    status_map: dict


def load_raw_tables(cfg: Config) -> RawTables:
    """Load historical Ergast CSVs without modifying their contents."""

    d = Path(cfg.data_dir)

    races = pd.read_csv(d / "races.csv")
    drivers = pd.read_csv(d / "drivers.csv")
    results = pd.read_csv(d / "results.csv")
    laps = pd.read_csv(d / "lap_times.csv")
    qualifying = pd.read_csv(d / "qualifying.csv")
    status = pd.read_csv(d / "status.csv")

    constructors_path = d / "constructors.csv"

    if constructors_path.exists():
        constructors = pd.read_csv(constructors_path)
    else:
        constructors = pd.DataFrame(
            columns=["constructorId", "constructorRef", "name"]
        )

    driver_ref = dict(
        zip(drivers["driverId"], drivers["driverRef"])
    )

    driver_id = dict(
        zip(drivers["driverRef"], drivers["driverId"])
    )

    if "constructorRef" in constructors.columns:
        constructor_ref = dict(
            zip(
                constructors["constructorId"],
                constructors["constructorRef"],
            )
        )
    elif "name" in constructors.columns:
        constructor_ref = dict(
            zip(
                constructors["constructorId"],
                constructors["name"],
            )
        )
    else:
        constructor_ref = {}

    status_map = dict(
        zip(
            status["statusId"],
            status["status"],
        )
    )

    return RawTables(
        races=races,
        drivers=drivers,
        results=results,
        laps=laps,
        qualifying=qualifying,
        constructors=constructors,
        status=status,
        driver_ref=driver_ref,
        driver_id=driver_id,
        constructor_ref=constructor_ref,
        status_map=status_map,
    )
