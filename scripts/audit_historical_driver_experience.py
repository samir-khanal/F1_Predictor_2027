
"""
audit_historical_driver_experience.py
=====================================

Phase 4A: Inspect pre-2014 F1 history for drivers appearing
in the project's 2014-2026 modelling period.

IMPORTANT:
- This is a read-only audit of the original Kaggle datasets.
- It does NOT change build_actual_starts.py.
- It does NOT classify historical records as actual starts yet.
- It does NOT change the existing 2014-2026 output.

Run from the project root:

    python scripts/audit_historical_driver_experience.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------
# 1. PROJECT IMPORTS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config


# ------------------------------------------------------------
# 2. SETTINGS
# ------------------------------------------------------------

TRAINING_START = config.FIRST_TRAINING_SEASON
TRAINING_END = config.LAST_TRAINING_SEASON

OUTPUT_DIR = config.PROCESSED_DIR

# Columns required from the original Kaggle CSV files.
RESULT_COLUMNS = [
    "raceId",
    "driverId",
    "constructorId",
    "grid",
    "position",
    "positionText",
    "laps",
    "statusId",
    "fastestLap",
    "fastestLapTime",
]

RACE_COLUMNS = [
    "raceId",
    "year",
    "round",
    "name",
]

DRIVER_COLUMNS = [
    "driverId",
    "forename",
    "surname",
    "code",
]

STATUS_COLUMNS = [
    "statusId",
    "status",
]


# ------------------------------------------------------------
# 3. LOAD ORIGINAL DATA
# ------------------------------------------------------------

def load_historical_data():
    """Load results and their race, driver and status information."""

    print("Loading original Kaggle datasets...")

    results_path = config.KAGGLE_DIR / "results.csv"
    races_path = config.KAGGLE_DIR / "races.csv"
    drivers_path = config.KAGGLE_DIR / "drivers.csv"
    status_path = config.KAGGLE_DIR / "status.csv"

    # Check that all required files exist.
    for path in [
        results_path,
        races_path,
        drivers_path,
        status_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required source file not found: {path}"
            )

    results = pd.read_csv(
        results_path,
        usecols=RESULT_COLUMNS,
        low_memory=False,
    )

    races = pd.read_csv(
        races_path,
        usecols=RACE_COLUMNS,
    )

    drivers = pd.read_csv(
        drivers_path,
        usecols=DRIVER_COLUMNS,
    )

    statuses = pd.read_csv(
        status_path,
        usecols=STATUS_COLUMNS,
    )

    # --------------------------------------------------------
    # Rename columns to consistent project-style names.
    # --------------------------------------------------------

    results = results.rename(columns={
        "raceId": "race_id",
        "driverId": "driver_id",
        "constructorId": "constructor_id",
        "positionText": "position_text",
        "statusId": "status_id",
    })

    races = races.rename(columns={
        "raceId": "race_id",
        "year": "season",
        "round": "round",
        "name": "race_name",
    })

    drivers = drivers.rename(columns={
        "driverId": "driver_id",
    })

    statuses = statuses.rename(columns={
        "statusId": "status_id",
    })

    # --------------------------------------------------------
    # Check lookup-table keys before merging.
    # --------------------------------------------------------

    if races["race_id"].duplicated().any():
        raise ValueError("Duplicate race IDs in races.csv.")

    if drivers["driver_id"].duplicated().any():
        raise ValueError("Duplicate driver IDs in drivers.csv.")

    if statuses["status_id"].duplicated().any():
        raise ValueError("Duplicate status IDs in status.csv.")

    # --------------------------------------------------------
    # Join race, driver and status information.
    # --------------------------------------------------------

    data = results.merge(
        races,
        on="race_id",
        how="left",
        validate="many_to_one",
    )

    data = data.merge(
        drivers,
        on="driver_id",
        how="left",
        validate="many_to_one",
    )

    data = data.merge(
        statuses,
        on="status_id",
        how="left",
        validate="many_to_one",
    )

    data["driver_name"] = (
        data["forename"].fillna("")
        + " "
        + data["surname"].fillna("")
    ).str.strip()

    # Convert relevant columns to numeric values.
    for column in [
        "season",
        "round",
        "driver_id",
        "constructor_id",
        "grid",
        "position",
        "laps",
        "fastestLap",
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    # Check that every result row has a valid season and driver.
    if data["season"].isna().any():
        raise ValueError(
            "Some result rows have no matching race season."
        )

    if data["driver_id"].isna().any():
        raise ValueError(
            "Some result rows have no valid driver ID."
        )

    print(f"Loaded result records: {len(data):,}")

    return data


# ------------------------------------------------------------
# 4. IDENTIFY DRIVERS IN THE MODELLING PERIOD
# ------------------------------------------------------------

def identify_training_drivers(data: pd.DataFrame) -> set[int]:
    """
    Identify drivers who have at least one result record
    during the project's 2014-2026 modelling period.
    """

    modern = data[
        data["season"].between(
            TRAINING_START,
            TRAINING_END,
        )
    ]

    driver_ids = set(
        modern["driver_id"].dropna().astype(int)
    )

    print(
        f"Drivers appearing in {TRAINING_START}-{TRAINING_END}: "
        f"{len(driver_ids)}"
    )

    return driver_ids


# ------------------------------------------------------------
# 5. BUILD DRIVER CAREER HISTORY AUDIT
# ------------------------------------------------------------

def build_driver_audit(
    data: pd.DataFrame,
    training_driver_ids: set[int],
) -> pd.DataFrame:
    """
    Summarise each modelling-period driver's earlier F1 history.

    This counts result entries and distinct seasons.
    It does NOT yet claim that every entry was an actual start.
    """

    relevant = data[
        data["driver_id"].isin(training_driver_ids)
    ].copy()

    # Only records before the first training season.
    earlier = relevant[
        relevant["season"] < TRAINING_START
    ].copy()

    # Summarise earlier records for each driver.
    earlier_summary = (
        earlier.groupby("driver_id")
        .agg(
            earliest_pre_training_season=("season", "min"),
            latest_pre_training_season=("season", "max"),
            pre_training_result_entries=("race_id", "size"),
            pre_training_seasons=("season", "nunique"),
        )
        .reset_index()
    )

    # Get each driver's name and earliest known F1 season.
    career_summary = (
        relevant.groupby("driver_id")
        .agg(
            driver_name=("driver_name", "first"),
            earliest_recorded_season=("season", "min"),
        )
        .reset_index()
    )

    # Start with every driver from the modelling period.
    audit = career_summary.merge(
        earlier_summary,
        on="driver_id",
        how="left",
        validate="one_to_one",
    )

    # Drivers without earlier records get zero previous entries.
    count_columns = [
        "pre_training_result_entries",
        "pre_training_seasons",
    ]

    for column in count_columns:
        audit[column] = audit[column].fillna(0).astype(int)

    audit["has_pre_training_history"] = (
        audit["pre_training_result_entries"] > 0
    ).astype(int)

    audit = audit.sort_values(
        [
            "has_pre_training_history",
            "earliest_recorded_season",
            "driver_name",
        ],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    return audit


# ------------------------------------------------------------
# 6. BUILD EARLIER STATUS FREQUENCY REPORT
# ------------------------------------------------------------

def build_status_report(
    earlier: pd.DataFrame,
) -> pd.DataFrame:
    """
    Count historical status descriptions.

    This helps us discover older status values that may not
    be handled by the existing actual-start classifier.
    """

    report = (
        earlier.groupby("status", dropna=False)
        .agg(
            result_entries=("race_id", "size"),
            distinct_drivers=("driver_id", "nunique"),
            distinct_seasons=("season", "nunique"),
        )
        .reset_index()
        .sort_values(
            "result_entries",
            ascending=False,
        )
    )

    return report


# ------------------------------------------------------------
# 7. MAIN
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("HISTORICAL DRIVER EXPERIENCE AUDIT")
    print("=" * 70)

    # Load the original data.
    data = load_historical_data()

    # Identify the drivers relevant to model training.
    training_driver_ids = identify_training_drivers(data)

    # Keep only records for those drivers.
    relevant = data[
        data["driver_id"].isin(training_driver_ids)
    ].copy()

    # Extract their pre-2014 records.
    earlier = relevant[
        relevant["season"] < TRAINING_START
    ].copy()

    # Build reports.
    driver_audit = build_driver_audit(
        data,
        training_driver_ids,
    )

    status_report = build_status_report(earlier)

    # --------------------------------------------------------
    # Save audit files separately from existing outputs.
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    driver_output = (
        OUTPUT_DIR / "historical_driver_experience_audit.csv"
    )

    records_output = (
        OUTPUT_DIR / "historical_pre2014_result_records.csv"
    )

    status_output = (
        OUTPUT_DIR / "historical_pre2014_status_frequency.csv"
    )

    # Save driver-level summary.
    driver_audit.to_csv(
        driver_output,
        index=False,
    )

    # Save individual earlier records for investigation.
    earlier_columns = [
        "season",
        "round",
        "race_name",
        "driver_id",
        "driver_name",
        "constructor_id",
        "grid",
        "position",
        "position_text",
        "laps",
        "status",
        "fastestLap",
        "fastestLapTime",
    ]

    earlier[
        earlier_columns
    ].sort_values(
        ["driver_id", "season", "round"]
    ).to_csv(
        records_output,
        index=False,
    )

    # Save the historical status frequency report.
    status_report.to_csv(
        status_output,
        index=False,
    )

    # --------------------------------------------------------
    # Print a readable summary.
    # --------------------------------------------------------

    drivers_with_history = driver_audit[
        driver_audit["has_pre_training_history"] == 1
    ]

    drivers_without_history = driver_audit[
        driver_audit["has_pre_training_history"] == 0
    ]

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    print(
        f"Drivers in modelling period: "
        f"{len(driver_audit)}"
    )

    print(
        f"Drivers with pre-{TRAINING_START} records: "
        f"{len(drivers_with_history)}"
    )

    print(
        f"Drivers without earlier records: "
        f"{len(drivers_without_history)}"
    )

    print(
        f"Earlier result entries: "
        f"{len(earlier):,}"
    )

    print(
        f"Earliest relevant historical season: "
        f"{int(earlier['season'].min()) if not earlier.empty else 'None'}"
    )

    print(
        f"Latest pre-training season: "
        f"{int(earlier['season'].max()) if not earlier.empty else 'None'}"
    )

    print("\n--- Drivers with the earliest career records ---")

    print(
        driver_audit[
            [
                "driver_id",
                "driver_name",
                "earliest_recorded_season",
                "earliest_pre_training_season",
                "pre_training_result_entries",
                "pre_training_seasons",
            ]
        ].head(20).to_string(index=False)
    )

    print("\n--- Most frequent pre-training status descriptions ---")

    print(
        status_report.head(30).to_string(index=False)
    )

    print("\n--- Saved audit files ---")

    print(driver_output)
    print(records_output)
    print(status_output)

    print("\n" + "=" * 70)
    print("HISTORICAL DRIVER AUDIT COMPLETE")
    print("No existing project outputs were modified.")
    print("=" * 70)


if __name__ == "__main__":
    main()
