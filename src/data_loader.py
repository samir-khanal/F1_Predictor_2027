"""
data_loader.py
==============
[Model/Data layer]
Loads the Kaggle 1950-2026 Ergast-style CSVs and joins them into
race-level results, qualifying, and standings tables with `season` and `round`.

Responsibilities:
- Load raw Ergast/Jolpica-style CSV files.
- Standardize column names.
- Parse qualifying and fastest-lap times into seconds.
- Join race, driver, constructor, and status information.
- Validate the historical results dataset.

This module does not create model features or fit models.

Actual headers (verified from your data/raw/kaggle/):
  races.csv                 : raceId, year, round, ..., name, date, ...
  results.csv               : resultId, raceId, driverId, constructorId, ..., positionText, ..., statusId, fastestLap
  qualifying.csv            : qualifyId, raceId, driverId, constructorId, position, q1, q2, q3
  driver_standings.csv      : ..., raceId, driverId, points, position, positionText, wins
  constructor_standings.csv : ..., raceId, constructorId, points, position, positionText, wins
  drivers.csv               : driverId, driverRef, number, code, ...
  constructors.csv          : constructorId, constructorRef, name, ...
  status.csv                : statusId, status

"""

from pathlib import Path
from typing import Optional

import pandas as pd

import config


# ---------------------------------------------------------------------
# 1. Generic CSV utilities
# ---------------------------------------------------------------------

def _load_csv(filename: str, required: bool = True) -> Optional[pd.DataFrame]:
    """Load a CSV from the configured Kaggle data directory."""

    path = Path(config.KAGGLE_DIR) / filename

    if not path.exists():
        if required:
            raise FileNotFoundError(
                f"Required data file not found: {path}\n"
                "Check that the CSV exists inside data/raw/kaggle/."
            )
        return None

    return pd.read_csv(path, low_memory=False)


def _rename_if_present(
    df: pd.DataFrame,
    rename_map: dict
) -> pd.DataFrame:
    """Rename only columns that exist in the supplied DataFrame."""

    available = {
        old: new
        for old, new in rename_map.items()
        if old in df.columns
    }

    return df.rename(columns=available)


def _to_numeric(
    df: pd.DataFrame,
    columns: list[str]
) -> pd.DataFrame:
    """Convert available columns to numeric values."""

    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def _parse_lap_time(value):
    """
    Convert a lap-time string into seconds.

    Examples:
        '1:23.456' -> 83.456
        '58.123'   -> 58.123
        '\\N'      -> NaN
    """

    if pd.isna(value):
        return float("nan")

    value = str(value).strip()

    if value in {"", "\\N", "nan", "None"}:
        return float("nan")

    try:
        if ":" in value:
            minutes, seconds = value.split(":", maxsplit=1)
            return int(minutes) * 60 + float(seconds)

        return float(value)

    except (ValueError, TypeError):
        return float("nan")


def _parse_time_columns(
    df: pd.DataFrame,
    columns: list[str]
) -> pd.DataFrame:
    """Parse available time columns into seconds."""

    for column in columns:
        if column in df.columns:
            df[column] = df[column].apply(_parse_lap_time)

    return df


def _merge_lookup(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str,
    validate: str = "many_to_one"
) -> pd.DataFrame:
    """
    Merge a lookup table while avoiding duplicate overlapping columns.

    The right-hand table should contain one row per lookup key.
    """

    if on not in left.columns:
        raise KeyError(f"Merge key '{on}' missing from left DataFrame.")

    if on not in right.columns:
        raise KeyError(f"Merge key '{on}' missing from right DataFrame.")

    duplicate_keys = right[on].duplicated().sum()

    if duplicate_keys:
        raise ValueError(
            f"Lookup table contains {duplicate_keys} duplicate values "
            f"for merge key '{on}'."
        )

    overlapping = [
        column
        for column in right.columns
        if column in left.columns and column != on
    ]

    right_clean = right.drop(columns=overlapping)

    return left.merge(
        right_clean,
        on=on,
        how="left",
        validate=validate
    )


# ---------------------------------------------------------------------
# 2. Lookup tables
# ---------------------------------------------------------------------

def load_races() -> pd.DataFrame:
    """Load and standardize race information."""

    df = _load_csv("races.csv")

    df = _rename_if_present(
        df,
        {
            "raceId": "race_id",
            "year": "season",
            "name": "race_name",
            "date": "race_date",
            "circuitId": "circuit_id",
        }
    )

    required_columns = {
        "race_id",
        "season",
        "round",
        "race_name",
        "race_date",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"races.csv is missing columns: {sorted(missing)}")

    df = _to_numeric(df, ["race_id", "season", "round", "circuit_id"])
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")

    return df


def load_drivers() -> pd.DataFrame:
    """Load and standardize driver information."""

    df = _load_csv("drivers.csv")

    df = _rename_if_present(
        df,
        {
            "driverId": "driver_id",
            "driverRef": "driver_ref",
            "code": "driver_code",
            "forename": "first_name",
            "surname": "last_name",
        }
    )

    if "driver_id" not in df.columns:
        raise ValueError("drivers.csv must contain driverId.")

    df = _to_numeric(df, ["driver_id"])

    if "driver_code" in df.columns:
        df["driver_code"] = df["driver_code"].astype("string").str.upper()

    return df


def load_constructors() -> pd.DataFrame:
    """Load and standardize constructor information."""

    df = _load_csv("constructors.csv")

    df = _rename_if_present(
        df,
        {
            "constructorId": "constructor_id",
            "constructorRef": "constructor_ref",
            "name": "constructor_name",
        }
    )

    if "constructor_id" not in df.columns:
        raise ValueError("constructors.csv must contain constructorId.")

    df = _to_numeric(df, ["constructor_id"])

    return df


def load_status() -> pd.DataFrame:
    """Load result-status descriptions."""

    df = _load_csv("status.csv")

    df = _rename_if_present(
        df,
        {
            "statusId": "status_id",
        }
    )

    if "status_id" not in df.columns:
        raise ValueError("status.csv must contain statusId.")

    df = _to_numeric(df, ["status_id"])

    return df


# ---------------------------------------------------------------------
# 3. Race results
# ---------------------------------------------------------------------

def load_results(
    season_start: Optional[int] = None,
    season_end: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load race results and attach race, driver, constructor, and status data.

    The default loads all available seasons. Optional season bounds
    filter the final merged results.
    """

    df = _load_csv("results.csv")

    df = _rename_if_present(
        df,
        {
            "resultId": "result_id",
            "raceId": "race_id",
            "driverId": "driver_id",
            "constructorId": "constructor_id",
            "number": "car_number",
            "grid": "grid_position",
            "position": "classified_position",
            "positionText": "position_text",
            "positionOrder": "position_order",
            "fastestLap": "fastest_lap_number",
            "rank": "fastest_lap_rank",
            "fastestLapTime": "fastest_lap_time",
            "fastestLapSpeed": "fastest_lap_speed",
            "statusId": "status_id",
        }
    )

    required_columns = {
        "race_id",
        "driver_id",
        "constructor_id",
        "points",
        "status_id",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"results.csv is missing required columns: {sorted(missing)}"
        )

    numeric_columns = [
        "result_id",
        "race_id",
        "driver_id",
        "constructor_id",
        "car_number",
        "grid_position",
        "classified_position",
        "position_order",
        "points",
        "laps",
        "fastest_lap_number",
        "fastest_lap_rank",
        "fastest_lap_speed",
        "status_id",
        "milliseconds",
    ]

    df = _to_numeric(df, numeric_columns)

    if "fastest_lap_time" in df.columns:
        df["fastest_lap_time_seconds"] = (
            df["fastest_lap_time"].apply(_parse_lap_time)
        )

    # Attach race metadata.
    df = _merge_lookup(df, load_races(), on="race_id")

    # Attach driver metadata.
    df = _merge_lookup(df, load_drivers(), on="driver_id")

    # Attach constructor metadata.
    df = _merge_lookup(df, load_constructors(), on="constructor_id")

    # Attach status descriptions.
    df = _merge_lookup(df, load_status(), on="status_id")

    if season_start is not None:
        df = df[df["season"] >= season_start]

    if season_end is not None:
        df = df[df["season"] <= season_end]

    return df.sort_values(
        ["season", "round", "race_id", "driver_id"]
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# 4. Qualifying
# ---------------------------------------------------------------------

def load_qualifying(
    season_start: Optional[int] = None,
    season_end: Optional[int] = None,
) -> pd.DataFrame:
    """Load qualifying results and parse Q1, Q2, and Q3 times."""

    df = _load_csv("qualifying.csv")

    df = _rename_if_present(
        df,
        {
            "qualifyId": "qualify_id",
            "raceId": "race_id",
            "driverId": "driver_id",
            "constructorId": "constructor_id",
            "number": "car_number",
            "position": "qualifying_position",
        }
    )

    required_columns = {
        "race_id",
        "driver_id",
        "constructor_id",
        "qualifying_position",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"qualifying.csv is missing columns: {sorted(missing)}"
        )

    df = _to_numeric(
        df,
        [
            "qualify_id",
            "race_id",
            "driver_id",
            "constructor_id",
            "car_number",
            "qualifying_position",
        ],
    )

    df = _parse_time_columns(df, ["q1", "q2", "q3"])

    df = _merge_lookup(df, load_races(), on="race_id")

    if season_start is not None:
        df = df[df["season"] >= season_start]

    if season_end is not None:
        df = df[df["season"] <= season_end]

    return df.sort_values(
        ["season", "round", "race_id", "driver_id"]
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# 5. Optional standings tables
# ---------------------------------------------------------------------

def load_driver_standings() -> Optional[pd.DataFrame]:
    """Load driver standings when the source file is available."""

    df = _load_csv("driver_standings.csv", required=False)

    if df is None:
        return None

    df = _rename_if_present(
        df,
        {
            "driverStandingsId": "driver_standings_id",
            "raceId": "race_id",
            "driverId": "driver_id",
            "positionText": "position_text",
        }
    )

    df = _to_numeric(
        df,
        [
            "driver_standings_id",
            "race_id",
            "driver_id",
            "points",
            "position",
            "wins",
        ],
    )

    return df


def load_constructor_standings() -> Optional[pd.DataFrame]:
    """Load constructor standings when the source file is available."""

    df = _load_csv("constructor_standings.csv", required=False)

    if df is None:
        return None

    df = _rename_if_present(
        df,
        {
            "constructorStandingsId": "constructor_standings_id",
            "raceId": "race_id",
            "constructorId": "constructor_id",
            "positionText": "position_text",
        }
    )

    df = _to_numeric(
        df,
        [
            "constructor_standings_id",
            "race_id",
            "constructor_id",
            "points",
            "position",
            "wins",
        ],
    )

    return df


# ---------------------------------------------------------------------
# 6. Validation and reporting
# ---------------------------------------------------------------------

def validate_results(
    results: pd.DataFrame,
    season_start: int = 2014,
    season_end: int = 2026,
) -> dict:
    """
    Validate the modelling-period results.

    A race-driver should normally have one result record per race.
    Duplicate records are reported as an error for investigation.
    """

    modelling = results[
        results["season"].between(season_start, season_end)
    ].copy()

    required_ids = [
        "race_id",
        "driver_id",
        "constructor_id",
        "season",
    ]

    missing_id_counts = {
        column: int(modelling[column].isna().sum())
        for column in required_ids
    }

    duplicate_count = int(
        modelling.duplicated(
            subset=["race_id", "driver_id"],
            keep=False
        ).sum()
    )

    missing_race_names = int(modelling["race_name"].isna().sum())
    missing_constructor_names = int(
        modelling["constructor_name"].isna().sum()
    )

    report = {
        "rows_in_modelling_period": len(modelling),
        "season_start": season_start,
        "season_end": season_end,
        "missing_id_counts": missing_id_counts,
        "duplicate_race_driver_rows": duplicate_count,
        "missing_race_names": missing_race_names,
        "missing_constructor_names": missing_constructor_names,
        "season_row_counts": (
            modelling.groupby("season")
            .size()
            .astype(int)
            .to_dict()
        ),
    }

    print("\n========== RESULTS VALIDATION ==========")
    print(f"Rows in modelling period: {report['rows_in_modelling_period']}")
    print(f"Duplicate race-driver rows: {duplicate_count}")
    print(f"Missing race names: {missing_race_names}")
    print(f"Missing constructor names: {missing_constructor_names}")

    print("\nMissing ID counts:")
    for column, count in missing_id_counts.items():
        print(f"  {column}: {count}")

    print("\nRows by season:")
    for season, count in report["season_row_counts"].items():
        print(f"  {season}: {count}")

    problems = (
        any(missing_id_counts.values())
        or duplicate_count > 0
        or missing_race_names > 0
        or missing_constructor_names > 0
    )

    if problems:
        print("\nWARNING: Validation found issues. Investigate before modelling.")
    else:
        print("\nPASS: Core result IDs and lookup joins are valid.")

    return report


def season_completeness_report(
    results: pd.DataFrame,
    qualifying: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare result and qualifying record counts by season.

    Differences are diagnostic only. Some drivers may not have a
    qualifying record because of DNS, non-qualification, or source gaps.
    """

    result_counts = (
        results.groupby("season")
        .size()
        .rename("result_rows")
    )

    qualifying_counts = (
        qualifying.groupby("season")
        .size()
        .rename("qualifying_rows")
    )

    report = pd.concat(
        [result_counts, qualifying_counts],
        axis=1
    ).fillna(0)

    report["result_rows"] = report["result_rows"].astype(int)
    report["qualifying_rows"] = report["qualifying_rows"].astype(int)
    report["difference"] = (
        report["result_rows"] - report["qualifying_rows"]
    )

    return report.reset_index().sort_values("season")


def load_core_data() -> dict:
    """Load the main datasets used by subsequent pipeline stages."""

    results = load_results(
        season_start=config.TRAIN_SEASONS[0],
        season_end=config.TRAIN_SEASONS[-1],
    )

    qualifying = load_qualifying(
        season_start=config.TRAIN_SEASONS[0],
        season_end=config.TRAIN_SEASONS[-1],
    )

    return {
        "results": results,
        "qualifying": qualifying,
        "races": load_races(),
        "drivers": load_drivers(),
        "constructors": load_constructors(),
        "status": load_status(),
    }
