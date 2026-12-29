
"""
Inspect duplicate raceId + driverId combinations in results.csv.

This is a diagnostic script only:
- It does not modify any CSV files.
- It displays duplicate records.
- It adds race names, seasons, and driver names for readability.
"""

from pathlib import Path
import pandas as pd


# Project paths
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kaggle"

RESULTS_FILE = RAW / "results.csv"
RACES_FILE = RAW / "races.csv"
DRIVERS_FILE = RAW / "drivers.csv"


def main():

    results = pd.read_csv(RESULTS_FILE)
    races = pd.read_csv(RACES_FILE)
    drivers = pd.read_csv(DRIVERS_FILE)

    # Find every row whose raceId + driverId combination occurs
    # more than once.
    duplicate_mask = results.duplicated(
        subset=["raceId", "driverId"],
        keep=False,
    )

    duplicates = results.loc[duplicate_mask].copy()

    print("=" * 75)
    print("DUPLICATE RESULTS INVESTIGATION")
    print("=" * 75)

    print(f"Total results rows: {len(results)}")
    print(f"Rows involved in duplicates: {len(duplicates)}")

    if duplicates.empty:
        print("\nNo duplicates found.")
        return

    # Add race information.
    duplicates = duplicates.merge(
        races[["raceId", "year", "round", "name"]],
        on="raceId",
        how="left",
        validate="many_to_one",
    )

    # Add driver information.
    duplicates = duplicates.merge(
        drivers[["driverId", "forename", "surname"]],
        on="driverId",
        how="left",
        validate="many_to_one",
    )

    duplicates["driver_name"] = (
        duplicates["forename"].fillna("")
        + " "
        + duplicates["surname"].fillna("")
    ).str.strip()

    # Count the number of duplicate groups.
    group_counts = (
        duplicates.groupby(["raceId", "driverId"])
        .size()
        .reset_index(name="number_of_rows")
    )

    print(f"Duplicate race-driver groups: {len(group_counts)}")

    print("\nDuplicate groups:")
    print(group_counts.to_string(index=False))

    # Display useful columns. Include all original result columns
    # so we can identify exactly why the records differ.
    display_columns = [
        "year",
        "round",
        "name",
        "driverId",
        "driver_name",
    ]

    extra_columns = [
        column
        for column in results.columns
        if column not in ["raceId", "driverId"]
    ]

    display_columns += extra_columns

    print("\n" + "=" * 75)
    print("FULL DUPLICATE RECORDS")
    print("=" * 75)

    print(
        duplicates[
            ["raceId"] + display_columns
        ].sort_values(
            ["year", "round", "driverId"]
        ).to_string(index=False)
    )

    # Save a diagnostic copy for inspection.
    output_file = ROOT / "data" / "processed" / "duplicate_results_inspection.csv"

    output_file.parent.mkdir(parents=True, exist_ok=True)
    duplicates.to_csv(output_file, index=False)

    print("\nDiagnostic file saved to:")
    print(output_file)

    print("\nNo original data files were modified.")


if __name__ == "__main__":
    main()
