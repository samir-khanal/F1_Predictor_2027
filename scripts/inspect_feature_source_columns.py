
"""
Inspect the exact columns available for feature engineering.

This script does not modify any data.
It only loads the existing datasets and prints their schemas.
"""

# ---------------------------------------------------------
# STEP 1: Make the project root available for imports
# ---------------------------------------------------------

import sys
from pathlib import Path

# Locate the project root (one directory above scripts).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add the project root to Python's import search path.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------
# STEP 2: Import project modules
# ---------------------------------------------------------

from src.data_loader import (
    load_results,
    load_qualifying,
    load_races,
    load_drivers,
    load_constructors,
)

from config import FIRST_TRAINING_SEASON, LAST_TRAINING_SEASON


# ---------------------------------------------------------
# STEP 3: Create a reusable dataset inspection function
# ---------------------------------------------------------

def inspect_dataset(name, dataframe):
    """Print the shape, columns and missing-value summary."""

    print("\n" + "=" * 75)
    print(f"{name.upper()} DATASET")
    print("=" * 75)

    print(f"Rows: {len(dataframe):,}")
    print(f"Columns: {len(dataframe.columns)}")

    print("\nAvailable columns:")

    for column in dataframe.columns:

        missing = dataframe[column].isna().sum()

        missing_pct = (
            missing / len(dataframe) * 100
            if len(dataframe) > 0
            else 0
        )

        print(
            f"{column:<35} "
            f"Missing: {missing:>6,} "
            f"({missing_pct:>6.2f}%)"
        )


# ---------------------------------------------------------
# STEP 4: Load and inspect the source datasets
# ---------------------------------------------------------

def main():

    print("=" * 75)
    print("FEATURE SOURCE DATA INSPECTION")
    print("=" * 75)

    print(f"Project root: {PROJECT_ROOT}")

    # Load historical race results.
    results = load_results(
        season_start=FIRST_TRAINING_SEASON,
        season_end=LAST_TRAINING_SEASON,
    )

    # Load historical qualifying results.
    qualifying = load_qualifying(
        season_start=FIRST_TRAINING_SEASON,
        season_end=LAST_TRAINING_SEASON,
    )

    # Load reference datasets.
    races = load_races()
    drivers = load_drivers()
    constructors = load_constructors()

    # Inspect each dataset independently.
    inspect_dataset("Race Results", results)
    inspect_dataset("Qualifying", qualifying)
    inspect_dataset("Races", races)
    inspect_dataset("Drivers", drivers)
    inspect_dataset("Constructors", constructors)

    print("\n" + "=" * 75)
    print("INSPECTION COMPLETE")
    print("=" * 75)


# ---------------------------------------------------------
# STEP 5: Run the script
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
