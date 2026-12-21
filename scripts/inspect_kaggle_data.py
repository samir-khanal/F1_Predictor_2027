
"""
inspect_kaggle_data.py
======================

Inspects the original Kaggle Ergast/Jolpica-style CSV files.

Purpose:
1. Verify that required CSV files exist.
2. Inspect actual column names and data types.
3. Check season coverage from 2014 through 2026.
4. Identify constructor names and IDs appearing in results.
5. Identify missing references and duplicate records.

This script does not modify any original data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow importing config.py from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config


# ============================================================
# 1. Configuration
# ============================================================

REQUIRED_FILES = [
    "results.csv",
    "races.csv",
    "constructors.csv",
]

START_SEASON = 2014
END_SEASON = 2026


# ============================================================
# 2. Load CSV safely
# ============================================================

def load_csv(filename: str) -> pd.DataFrame:
    """Load a CSV from the Kaggle data directory."""

    path = config.KAGGLE_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Check that your Kaggle CSV files are inside "
            "data/raw/kaggle/."
        )

    return pd.read_csv(path, low_memory=False)


# ============================================================
# 3. Inspect individual files
# ============================================================

def inspect_file(filename: str) -> pd.DataFrame:
    """Print basic information about a CSV and return its data."""

    df = load_csv(filename)

    print("\n" + "=" * 75)
    print(f"FILE: {filename}")
    print("=" * 75)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumn names:")
    print(list(df.columns))

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nFirst 3 records:")
    print(df.head(3).to_string(index=False))

    print("\nMissing values:")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values.")
    else:
        print(missing.to_string())

    return df


# ============================================================
# 4. Build constructor-season inventory
# ============================================================

def inspect_constructor_inventory(
    results: pd.DataFrame,
    races: pd.DataFrame,
    constructors: pd.DataFrame,
) -> pd.DataFrame:
    """
    Discover every constructor-season combination appearing
    in race results between 2014 and 2026.

    No constructor IDs or names are hardcoded.
    """

    required = {
        "results": {"raceId", "constructorId"},
        "races": {"raceId", "year"},
        "constructors": {"constructorId", "name"},
    }

    for label, df in [
        ("results", results),
        ("races", races),
        ("constructors", constructors),
    ]:
        missing = required[label] - set(df.columns)

        if missing:
            raise ValueError(
                f"{label}.csv is missing required columns: "
                f"{sorted(missing)}"
            )

    inventory = (
        results[["raceId", "constructorId"]]
        .merge(
            races[["raceId", "year"]],
            on="raceId",
            how="left",
            validate="many_to_one",
            indicator="race_merge",
        )
        .merge(
            constructors[["constructorId", "name"]],
            on="constructorId",
            how="left",
            validate="many_to_one",
            indicator="constructor_merge",
        )
    )

    print("\n" + "=" * 75)
    print("JOIN QUALITY")
    print("=" * 75)

    missing_races = int((inventory["race_merge"] == "left_only").sum())
    missing_constructors = int(
        (inventory["constructor_merge"] == "left_only").sum()
    )

    print(f"Result rows without a matching race: {missing_races}")
    print(
        "Result rows without a matching constructor: "
        f"{missing_constructors}"
    )

    inventory = inventory.drop(
        columns=["race_merge", "constructor_merge"]
    )

    inventory["year"] = pd.to_numeric(
        inventory["year"], errors="coerce"
    )

    inventory = inventory[
        inventory["year"].between(START_SEASON, END_SEASON)
    ].copy()

    inventory = inventory.rename(
        columns={
            "year": "season",
            "constructorId": "constructor_id",
            "name": "constructor_name",
        }
    )

    inventory["season"] = inventory["season"].astype(int)

    inventory = (
        inventory[
            ["season", "constructor_id", "constructor_name"]
        ]
        .drop_duplicates()
        .sort_values(["season", "constructor_id"])
        .reset_index(drop=True)
    )

    print("\n" + "=" * 75)
    print("CONSTRUCTOR-SEASON INVENTORY")
    print("=" * 75)

    print(f"Unique constructor-season combinations: {len(inventory)}")

    print("\nConstructors appearing in each season:")

    season_counts = (
        inventory.groupby("season")["constructor_id"]
        .nunique()
    )

    for season in range(START_SEASON, END_SEASON + 1):
        print(
            f"{season}: "
            f"{int(season_counts.get(season, 0))} constructors"
        )

    print("\nActual constructor names and IDs:")

    print(
        inventory[
            ["season", "constructor_id", "constructor_name"]
        ].to_string(index=False)
    )

    return inventory


# ============================================================
# 5. Check duplicate result keys
# ============================================================

def inspect_result_duplicates(results: pd.DataFrame) -> None:
    """Check whether a race-driver combination appears twice."""

    print("\n" + "=" * 75)
    print("RESULT DUPLICATE CHECK")
    print("=" * 75)

    required = {"raceId", "driverId"}

    if not required.issubset(results.columns):
        print("Cannot check duplicates: required columns are missing.")
        return

    duplicates = results.duplicated(
        subset=["raceId", "driverId"],
        keep=False,
    )

    count = int(duplicates.sum())

    print(f"Rows involved in duplicate race-driver keys: {count}")

    if count:
        print(
            results.loc[
                duplicates,
                ["raceId", "driverId", "constructorId"],
            ].head(20).to_string(index=False)
        )


# ============================================================
# 6. Main
# ============================================================

def main() -> None:
    print("\nF1 PROJECT — KAGGLE DATA INSPECTION")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Kaggle directory: {config.KAGGLE_DIR}")

    # Check required files before starting.
    missing_files = [
        filename
        for filename in REQUIRED_FILES
        if not (config.KAGGLE_DIR / filename).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing required Kaggle files:\n"
            + "\n".join(missing_files)
        )

    # Inspect the three files needed for metadata generation.
    results = inspect_file("results.csv")
    races = inspect_file("races.csv")
    constructors = inspect_file("constructors.csv")

    # Discover the actual constructor inventory.
    inventory = inspect_constructor_inventory(
        results,
        races,
        constructors,
    )

    # Check result key integrity.
    inspect_result_duplicates(results)

    print("\n" + "=" * 75)
    print("INSPECTION COMPLETED")
    print("=" * 75)

    print(
        "No original CSV files were modified. "
        "The constructor inventory is ready for review."
    )


if __name__ == "__main__":
    main()
