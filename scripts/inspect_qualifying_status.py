
"""
Inspect missing qualifying records and qualifying-only records.

Purpose:
1. Find race-result records without matching qualifying records.
2. Find qualifying records without matching race-result records.
3. Attach readable race, driver, constructor and status descriptions.
4. Investigate suspicious records without assuming why data is missing.

Important:
Missing qualifying information is preserved as missing.
We do not replace missing qualifying positions with zero or grid positions.
"""

from pathlib import Path
import sys

import pandas as pd


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

# Locate the project root automatically.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Allow this script to import project modules if needed later.
sys.path.insert(0, str(PROJECT_ROOT))

KAGGLE_DIR = PROJECT_ROOT / "data" / "raw" / "kaggle"


# ------------------------------------------------------------
# 2. LOAD THE REQUIRED CSV FILES
# ------------------------------------------------------------

def load_data():
    """Load the CSV files needed for qualifying investigation."""

    required_files = {
        "results": "results.csv",
        "qualifying": "qualifying.csv",
        "races": "races.csv",
        "drivers": "drivers.csv",
        "constructors": "constructors.csv",
        "statuses": "status.csv",
    }

    data = {}

    for key, filename in required_files.items():

        file_path = KAGGLE_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Could not find {filename} at: {file_path}"
            )

        data[key] = pd.read_csv(file_path)

        print(
            f"Loaded {filename}: "
            f"{len(data[key]):,} rows"
        )

    return data


# ------------------------------------------------------------
# 3. FIND RESULTS WITHOUT QUALIFYING RECORDS
# ------------------------------------------------------------

def find_results_without_qualifying(
    results: pd.DataFrame,
    qualifying: pd.DataFrame,
) -> pd.DataFrame:
    """
    Find drivers who have a race-result record but no
    matching qualifying record for that race.
    """

    result_keys = results[["raceId", "driverId"]].drop_duplicates()

    qualifying_keys = qualifying[
        ["raceId", "driverId"]
    ].drop_duplicates()

    comparison = result_keys.merge(
        qualifying_keys,
        on=["raceId", "driverId"],
        how="left",
        indicator=True,
    )

    missing_keys = comparison[
        comparison["_merge"] == "left_only"
    ][["raceId", "driverId"]]

    missing_records = results.merge(
        missing_keys,
        on=["raceId", "driverId"],
        how="inner",
    )

    return missing_records


# ------------------------------------------------------------
# 4. FIND QUALIFYING RECORDS WITHOUT RACE RESULTS
# ------------------------------------------------------------

def find_qualifying_without_results(
    results: pd.DataFrame,
    qualifying: pd.DataFrame,
) -> pd.DataFrame:
    """
    Find drivers who have a qualifying record but no
    matching race-result record.
    """

    result_keys = results[["raceId", "driverId"]].drop_duplicates()

    qualifying_keys = qualifying[
        ["raceId", "driverId"]
    ].drop_duplicates()

    comparison = qualifying_keys.merge(
        result_keys,
        on=["raceId", "driverId"],
        how="left",
        indicator=True,
    )

    missing_keys = comparison[
        comparison["_merge"] == "left_only"
    ][["raceId", "driverId"]]

    missing_records = qualifying.merge(
        missing_keys,
        on=["raceId", "driverId"],
        how="inner",
    )

    return missing_records


# ------------------------------------------------------------
# 5. ADD HUMAN-READABLE DESCRIPTIONS
# ------------------------------------------------------------


def merge_lookup_safely(
    left: pd.DataFrame,
    right: pd.DataFrame,
    join_key: str,
) -> pd.DataFrame:
    """
    Merge a lookup table without creating duplicate columns.

    Why this is needed:
    Both tables may contain columns such as 'source'.
    Pandas normally adds suffixes like source_x and source_y.
    Repeated merges can cause suffix collisions.

    This function removes overlapping columns from the
    right-hand lookup table, except for the join key.
    """

    # Identify columns that exist in both DataFrames.
    overlapping_columns = (
        set(left.columns) & set(right.columns)
    )

    # Never remove the column used to perform the merge.
    overlapping_columns.discard(join_key)

    # Keep only lookup columns that are not already present.
    right_clean = right.drop(
        columns=list(overlapping_columns),
        errors="ignore",
    )

    # Perform a validated many-to-one merge.
    return left.merge(
        right_clean,
        on=join_key,
        how="left",
        validate="many_to_one",
    )


def add_descriptions(
    data: pd.DataFrame,
    races: pd.DataFrame,
    drivers: pd.DataFrame,
    constructors: pd.DataFrame,
    statuses: pd.DataFrame,
    is_result_data: bool,
) -> pd.DataFrame:
    """
    Attach readable race, driver, constructor and status
    descriptions without creating duplicate columns.
    """

    output = data.copy()

    # Rename lookup columns before merging.
    race_lookup = races.rename(
        columns={"name": "race_name"}
    )

    constructor_lookup = constructors.rename(
        columns={"name": "constructor_name"}
    )

    driver_lookup = drivers.rename(
        columns={
            "forename": "first_name",
            "surname": "last_name",
        }
    )

    # 1. Add race information.
    output = merge_lookup_safely(
        output,
        race_lookup,
        join_key="raceId",
    )

    # 2. Add driver information.
    output = merge_lookup_safely(
        output,
        driver_lookup,
        join_key="driverId",
    )

    # 3. Add constructor information when available.
    if "constructorId" in output.columns:

        output = merge_lookup_safely(
            output,
            constructor_lookup,
            join_key="constructorId",
        )

    # 4. Add status descriptions for race-result records.
    if is_result_data:

        output = merge_lookup_safely(
            output,
            statuses,
            join_key="statusId",
        )

        output = output.rename(
            columns={"status": "status_description"}
        )

    # 5. Combine driver first and last names.
    output["driver_name"] = (
        output["first_name"].fillna("")
        + " "
        + output["last_name"].fillna("")
    ).str.strip()

    return output



# ------------------------------------------------------------
# 6. MAIN INVESTIGATION
# ------------------------------------------------------------

def main():

    print("\n" + "=" * 75)
    print("QUALIFYING DATA INVESTIGATION")
    print("=" * 75)

    # Load source files.
    data = load_data()

    results = data["results"]
    qualifying = data["qualifying"]
    races = data["races"]
    drivers = data["drivers"]
    constructors = data["constructors"]
    statuses = data["statuses"]

    # Restrict investigation to our modelling seasons.
    results = results[
        results["raceId"].isin(
            races.loc[
                races["year"].between(2014, 2026),
                "raceId",
            ]
        )
    ].copy()

    qualifying = qualifying[
        qualifying["raceId"].isin(
            races.loc[
                races["year"].between(2014, 2026),
                "raceId",
            ]
        )
    ].copy()

    # Find unmatched records.
    missing_qualifying = find_results_without_qualifying(
        results,
        qualifying,
    )

    qualifying_only = find_qualifying_without_results(
        results,
        qualifying,
    )

    # Attach readable descriptions.
    missing_qualifying = add_descriptions(
        missing_qualifying,
        races,
        drivers,
        constructors,
        statuses,
        is_result_data=True,
    )

    qualifying_only = add_descriptions(
        qualifying_only,
        races,
        drivers,
        constructors,
        statuses,
        is_result_data=False,
    )

    # --------------------------------------------------------
    # 7. SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SUMMARY")
    print("=" * 75)

    print(
        "Result records without qualifying:",
        len(missing_qualifying),
    )

    print(
        "Qualifying records without results:",
        len(qualifying_only),
    )

    # --------------------------------------------------------
    # 8. DISPLAY MISSING QUALIFYING RECORDS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("RESULTS WITHOUT QUALIFYING RECORDS")
    print("=" * 75)

    display_columns = [
        "year",
        "round",
        "race_name",
        "driver_name",
        "constructor_name",
        "position",
        "positionText",
        "grid",
        "laps",
        "points",
        "status_description",
    ]

    # Select only columns that actually exist.
    display_columns = [
        column
        for column in display_columns
        if column in missing_qualifying.columns
    ]

    print(
        missing_qualifying[display_columns]
        .sort_values(["year", "round", "driver_name"])
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # 9. STATUS FREQUENCY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("STATUS FREQUENCY IN MISSING QUALIFYING RECORDS")
    print("=" * 75)

    if "status_description" in missing_qualifying.columns:

        print(
            missing_qualifying[
                "status_description"
            ].value_counts(dropna=False).to_string()
        )

    # --------------------------------------------------------
    # 10. SEASON-BY-SEASON COUNTS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("MISSING QUALIFYING RECORDS BY SEASON")
    print("=" * 75)

    if not missing_qualifying.empty:

        print(
            missing_qualifying.groupby("year")
            .size()
            .to_string()
        )

    # --------------------------------------------------------
    # 11. FOCUSED INVESTIGATION: 2014 ABU DHABI
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("2014 ABU DHABI INVESTIGATION")
    print("=" * 75)

    abu_dhabi = missing_qualifying[
        (missing_qualifying["race_name"] == "Abu Dhabi Grand Prix")
        & (missing_qualifying["year"] == 2014)
    ]

    if abu_dhabi.empty:
        print("No missing qualifying records found.")
    else:

        print(
            abu_dhabi[display_columns].to_string(index=False)
        )

    # --------------------------------------------------------
    # 12. FOCUSED INVESTIGATION: 2026 UNKNOWN STATUS
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("2026 MISSING QUALIFYING RECORDS")
    print("=" * 75)

    records_2026 = missing_qualifying[
        missing_qualifying["year"] == 2026
    ]

    if records_2026.empty:
        print("No missing qualifying records found.")
    else:

        print(
            records_2026[display_columns].to_string(index=False)
        )

    # --------------------------------------------------------
    # 13. QUALIFYING WITHOUT RACE RESULT
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("QUALIFYING RECORDS WITHOUT RACE RESULTS")
    print("=" * 75)

    qualifying_columns = [
        "year",
        "round",
        "race_name",
        "driver_name",
        "constructor_name",
        "position",
    ]

    qualifying_columns = [
        column
        for column in qualifying_columns
        if column in qualifying_only.columns
    ]

    if qualifying_only.empty:

        print("No qualifying-only records found.")

    else:

        print(
            qualifying_only[qualifying_columns]
            .sort_values(["year", "round", "driver_name"])
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # 14. SAVE INVESTIGATION OUTPUTS
    # --------------------------------------------------------

    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    missing_path = output_dir / "results_without_qualifying.csv"
    qualifying_only_path = output_dir / "qualifying_without_results.csv"

    missing_qualifying.to_csv(
        missing_path,
        index=False,
    )

    qualifying_only.to_csv(
        qualifying_only_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("INVESTIGATION FILES SAVED")
    print("=" * 75)

    print(missing_path)
    print(qualifying_only_path)

    print("\nInvestigation completed successfully.")


# ------------------------------------------------------------
# 15. RUN THE SCRIPT
# ------------------------------------------------------------

if __name__ == "__main__":
    main()
