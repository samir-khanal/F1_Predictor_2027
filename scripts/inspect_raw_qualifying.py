
"""
Inspect the original CSV records behind qualifying-data mismatches.

This script deliberately reads the original CSV files rather than
relying only on the merged DataFrames.

Why?
----
We want to check whether the records are absent from the source files
or whether a merge/standardization problem caused the mismatch.
"""

import sys
from pathlib import Path

import pandas as pd

# Add the project root so that config.py can be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def main():
    # Read the original CSV files.
    raw_dir = Path(config.KAGGLE_DIR)

    results = pd.read_csv(
        raw_dir / "results.csv",
        low_memory=False,
    )

    qualifying = pd.read_csv(
        raw_dir / "qualifying.csv",
        low_memory=False,
    )

    races = pd.read_csv(
        raw_dir / "races.csv",
        low_memory=False,
    )

    drivers = pd.read_csv(
        raw_dir / "drivers.csv",
        low_memory=False,
    )

    # Standardize only the ID columns needed for comparison.
    results = results.rename(
        columns={
            "raceId": "race_id",
            "driverId": "driver_id",
        }
    )

    qualifying = qualifying.rename(
        columns={
            "raceId": "race_id",
            "driverId": "driver_id",
        }
    )

    races = races.rename(
        columns={
            "raceId": "race_id",
            "year": "season",
            "name": "race_name",
        }
    )

    drivers = drivers.rename(
        columns={
            "driverId": "driver_id",
            "code": "driver_code",
            "forename": "first_name",
            "surname": "last_name",
        }
    )

    # Restrict the investigation to our modelling seasons.
    races = races[
        races["season"].between(2014, 2026)
    ]

    valid_race_ids = set(races["race_id"])

    results = results[
        results["race_id"].isin(valid_race_ids)
    ]

    qualifying = qualifying[
        qualifying["race_id"].isin(valid_race_ids)
    ]

    # Find result records with no corresponding qualifying record.
    missing_quali = (
        results[["race_id", "driver_id"]]
        .drop_duplicates()
        .merge(
            qualifying[["race_id", "driver_id"]].drop_duplicates(),
            on=["race_id", "driver_id"],
            how="left",
            indicator=True,
        )
    )

    missing_quali = missing_quali[
        missing_quali["_merge"] == "left_only"
    ].drop(columns="_merge")

    # Find qualifying records with no corresponding result record.
    qualifying_only = (
        qualifying[["race_id", "driver_id"]]
        .drop_duplicates()
        .merge(
            results[["race_id", "driver_id"]].drop_duplicates(),
            on=["race_id", "driver_id"],
            how="left",
            indicator=True,
        )
    )

    qualifying_only = qualifying_only[
        qualifying_only["_merge"] == "left_only"
    ].drop(columns="_merge")

    # Add readable race information.
    missing_quali = missing_quali.merge(
        races[["race_id", "season", "round", "race_name"]],
        on="race_id",
        how="left",
    )

    missing_quali = missing_quali.merge(
        drivers[["driver_id", "driver_code", "first_name", "last_name"]],
        on="driver_id",
        how="left",
    )

    # Add original race-result details.
    missing_quali = missing_quali.merge(
        results[
            [
                "race_id",
                "driver_id",
                "positionText",
                "statusId",
                "grid",
                "laps",
                "points",
            ]
        ],
        on=["race_id", "driver_id"],
        how="left",
    )

    print("\n========== RAW SOURCE: MISSING QUALIFYING ==========")

    print(
        missing_quali[
            [
                "season",
                "round",
                "race_name",
                "driver_code",
                "first_name",
                "last_name",
                "positionText",
                "statusId",
                "grid",
                "laps",
                "points",
            ]
        ]
        .sort_values(["season", "round", "driver_code"])
        .to_string(index=False)
    )

    # Identify the driver behind the qualifying-only record.
    qualifying_only = qualifying_only.merge(
        races[["race_id", "season", "round", "race_name"]],
        on="race_id",
        how="left",
    )

    qualifying_only = qualifying_only.merge(
        drivers[
            ["driver_id", "driver_code", "first_name", "last_name"]
        ],
        on="driver_id",
        how="left",
    )

    print("\n========== RAW SOURCE: QUALIFYING WITHOUT RESULT ==========")

    print(
        qualifying_only.sort_values(
            ["season", "round", "driver_id"]
        ).to_string(index=False)
    )

    print("\nRaw source investigation completed.")


if __name__ == "__main__":
    main()
