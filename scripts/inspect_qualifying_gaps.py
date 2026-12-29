
"""
Inspect differences between race-result and qualifying records.

Why do we need this?
--------------------
Our prediction model will use qualifying performance as an input.

Before calculating qualifying-related features, we need to understand
which driver-race records are missing from either dataset.

We compare records using:
    race_id + driver_id

This combination identifies a driver's entry in a particular race.
"""

import sys
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# 1. Make the project root importable
# ---------------------------------------------------------------------

# When Python runs a script inside the scripts/ folder, it may not
# automatically include the project root in its module search path.
# Adding the root allows us to import src.data_loader reliably.

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Import the central data loader we created in Phase 3A.
from src.data_loader import load_core_data


# ---------------------------------------------------------------------
# 2. Compare result and qualifying records
# ---------------------------------------------------------------------

def inspect_qualifying_gaps(
    results: pd.DataFrame,
    qualifying: pd.DataFrame,
) -> None:
    """
    Find driver-race records missing from either dataset.

    Parameters
    ----------
    results:
        Race-result DataFrame.

    qualifying:
        Qualifying DataFrame.

    Returns
    -------
    None
        Prints the missing-record reports.
    """

    # These columns identify one driver in one particular race.
    matching_keys = ["race_id", "driver_id"]

    # Keep only the columns needed for comparison.
    # drop_duplicates() protects the comparison from accidental
    # repeated keys in either input DataFrame.
    result_keys = (
        results[matching_keys]
        .drop_duplicates()
        .copy()
    )

    qualifying_keys = (
        qualifying[matching_keys]
        .drop_duplicates()
        .copy()
    )

    # -------------------------------------------------------------
    # A. Find race results without qualifying records
    # -------------------------------------------------------------

    # An indicator column is created by merge().
    #
    # "left_only" means the record exists in results but not
    # in qualifying.
    missing_qualifying = result_keys.merge(
        qualifying_keys,
        on=matching_keys,
        how="left",
        indicator=True,
    )

    missing_qualifying = missing_qualifying[
        missing_qualifying["_merge"] == "left_only"
    ].drop(columns="_merge")

    # Attach readable details so we can understand the missing rows.
    missing_qualifying = missing_qualifying.merge(
        results[
            [
                "race_id",
                "driver_id",
                "season",
                "round",
                "race_name",
                "driver_code",
                "constructor_name",
                "position_text",
                "status",
            ]
        ].drop_duplicates(subset=matching_keys),
        on=matching_keys,
        how="left",
    )

    # -------------------------------------------------------------
    # B. Find qualifying records without race results
    # -------------------------------------------------------------

    # Here we reverse the comparison.
    #
    # "left_only" now means the record exists in qualifying but
    # not in results.
    qualifying_only = qualifying_keys.merge(
        result_keys,
        on=matching_keys,
        how="left",
        indicator=True,
    )

    qualifying_only = qualifying_only[
        qualifying_only["_merge"] == "left_only"
    ].drop(columns="_merge")

    # Attach season, race and driver information.
    qualifying_only = qualifying_only.merge(
        qualifying[
            [
                "race_id",
                "driver_id",
                "season",
                "round",
                "race_name",
                "qualifying_position",
            ]
        ].drop_duplicates(subset=matching_keys),
        on=matching_keys,
        how="left",
    )

    # -------------------------------------------------------------
    # C. Display summary
    # -------------------------------------------------------------

    print("\n========== QUALIFYING GAP SUMMARY ==========")

    print(
        "Unique driver-race result records:",
        len(result_keys),
    )

    print(
        "Unique driver-race qualifying records:",
        len(qualifying_keys),
    )

    print(
        "Result records without qualifying:",
        len(missing_qualifying),
    )

    print(
        "Qualifying records without results:",
        len(qualifying_only),
    )

    # -------------------------------------------------------------
    # D. Display missing qualifying records by season
    # -------------------------------------------------------------

    print("\n========== RESULTS WITHOUT QUALIFYING ==========")

    if missing_qualifying.empty:
        print("No missing qualifying records found.")
    else:
        print(
            missing_qualifying[
                [
                    "season",
                    "round",
                    "race_name",
                    "driver_code",
                    "constructor_name",
                    "position_text",
                    "status",
                ]
            ]
            .sort_values(["season", "round", "driver_code"])
            .to_string(index=False)
        )

        print("\nMissing qualifying records by season:")

        print(
            missing_qualifying
            .groupby("season")
            .size()
            .to_string()
        )

    # -------------------------------------------------------------
    # E. Display qualifying-only records
    # -------------------------------------------------------------

    print("\n========== QUALIFYING WITHOUT RESULTS ==========")

    if qualifying_only.empty:
        print("No qualifying-only records found.")
    else:
        print(
            qualifying_only[
                [
                    "season",
                    "round",
                    "race_name",
                    "driver_id",
                    "qualifying_position",
                ]
            ]
            .sort_values(["season", "round", "driver_id"])
            .to_string(index=False)
        )

        print("\nQualifying-only records by season:")

        print(
            qualifying_only
            .groupby("season")
            .size()
            .to_string()
        )


# ---------------------------------------------------------------------
# 3. Run the investigation
# ---------------------------------------------------------------------

def main():
    """Load historical data and inspect qualifying-record differences."""

    print("Loading results and qualifying data...")

    data = load_core_data()

    results = data["results"]
    qualifying = data["qualifying"]

    inspect_qualifying_gaps(
        results=results,
        qualifying=qualifying,
    )

    print("\nQualifying gap investigation completed.")


if __name__ == "__main__":
    main()
