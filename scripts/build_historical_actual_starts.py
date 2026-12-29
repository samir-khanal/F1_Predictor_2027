"""
build_historical_actual_starts.py
=================================

PHASE 4D: Historical actual-start classification (2000-2013).

Purpose:
    Calculate historical race starts for drivers appearing in our
    2014-2026 modelling period.

Important:
    Reuses the SAME is_actual_start() function from the already
    validated build_actual_starts.py script.

    Does NOT modify:
        - build_actual_starts.py
        - config.py
        - existing 2014-2026 output files

Input:
    Original Kaggle Ergast-style CSV files.

Outputs:
    1. historical_actual_starts_by_season_driver.csv
       One row per season and relevant driver.

    2. historical_start_classification_review.csv
       Zero-lap records with positionText = R.
       These are classified using the existing rules but retained
       for additional inspection.

Run:
    python scripts/build_historical_actual_starts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Make project root available for importing config.py.
sys.path.insert(0, str(PROJECT_ROOT))

import config


# Import the exact classifier used by the validated modern script.
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_actual_starts import is_actual_start


# ============================================================
# 2. HISTORICAL SETTINGS
# ============================================================

HISTORICAL_START = 2000
HISTORICAL_END = 2013

MODELLING_START = 2014
MODELLING_END = 2026


# ============================================================
# 3. LOAD ORIGINAL DATA
# ============================================================

def load_source_data():
    """
    Load original Kaggle CSV files.

    We load the complete results and race lookup because we need
    to identify drivers appearing in 2014-2026 before selecting
    their earlier records.
    """

    print("\nLoading original Kaggle datasets...")

    data_dir = config.KAGGLE_DIR

    results = pd.read_csv(
        data_dir / "results.csv",
        low_memory=False
    )

    status = pd.read_csv(
        data_dir / "status.csv"
    )

    races = pd.read_csv(
        data_dir / "races.csv"
    )

    drivers = pd.read_csv(
        data_dir / "drivers.csv"
    )

    print(f"Loaded result rows: {len(results):,}")

    # Standardise column names to match the existing classifier.
    results = results.rename(columns={
        "raceId": "race_id",
        "driverId": "driver_id",
        "statusId": "status_id",
        "positionText": "position_text",
    })

    status = status.rename(columns={
        "statusId": "status_id"
    })

    races = races.rename(columns={
        "raceId": "race_id",
        "year": "season",
    })

    drivers = drivers.rename(columns={
        "driverId": "driver_id"
    })

    return results, status, races, drivers


# ============================================================
# 4. IDENTIFY RELEVANT DRIVERS
# ============================================================

def identify_modelling_drivers(
    results: pd.DataFrame,
    races: pd.DataFrame
) -> set:
    """
    Identify drivers appearing in at least one race result
    during 2014-2026.

    This is our relevant historical driver population.

    We do NOT restrict this to the 2014 grid.
    """

    result_with_seasons = results.merge(
        races[["race_id", "season"]],
        on="race_id",
        how="left"
    )

    modelling_records = result_with_seasons[
        result_with_seasons["season"].between(
            MODELLING_START,
            MODELLING_END
        )
    ]

    relevant_driver_ids = set(
        modelling_records["driver_id"].dropna().astype(int)
    )

    print(
        "\nDrivers appearing in "
        f"{MODELLING_START}-{MODELLING_END}: "
        f"{len(relevant_driver_ids)}"
    )

    return relevant_driver_ids


# ============================================================
# 5. BUILD HISTORICAL RECORDS
# ============================================================

def load_historical_records(
    results: pd.DataFrame,
    status: pd.DataFrame,
    races: pd.DataFrame,
    drivers: pd.DataFrame,
    relevant_driver_ids: set
) -> pd.DataFrame:
    """
    Select records from 2000-2013 belonging to relevant drivers.

    Then attach:
        - Race season and round
        - Driver names
        - Status descriptions
    """

    df = results.copy()

    # Join status descriptions.
    df = df.merge(
        status,
        on="status_id",
        how="left"
    )

    # Join race information.
    df = df.merge(
        races[["race_id", "season", "round"]],
        on="race_id",
        how="left"
    )

    # Join driver information.
    df = df.merge(
        drivers[[
            "driver_id",
            "forename",
            "surname",
            "code"
        ]],
        on="driver_id",
        how="left"
    )

    df["driver_name"] = (
        df["forename"].fillna("")
        + " "
        + df["surname"].fillna("")
    ).str.strip()

    # Keep only the historical seasons.
    df = df[
        df["season"].between(
            HISTORICAL_START,
            HISTORICAL_END
        )
    ].copy()

    # Keep only drivers relevant to our modelling period.
    df = df[
        df["driver_id"].isin(relevant_driver_ids)
    ].copy()

    # Ensure season and identifiers have consistent types.
    df["season"] = pd.to_numeric(
        df["season"],
        errors="coerce"
    )

    df["driver_id"] = pd.to_numeric(
        df["driver_id"],
        errors="coerce"
    )

    print(
        f"\nRelevant historical records "
        f"({HISTORICAL_START}-{HISTORICAL_END}): "
        f"{len(df):,}"
    )

    print(
        "Drivers with historical records: "
        f"{df['driver_id'].nunique()}"
    )

    return df


# ============================================================
# 6. CLASSIFY HISTORICAL STARTS
# ============================================================

def classify_historical(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply the exact existing actual-start classifier.

    The existing classifier returns:
        1 = counted as an actual start
        0 = not counted as an actual start

    Important:
        0 is NOT automatically equivalent to a confirmed DNS.

    We retain the original evidence in the review file.
    """

    df = df.copy()

    print("\nApplying existing actual-start classification rules...")

    # Reuse the validated function without changing its rules.
    df["is_start"] = df.apply(
        is_actual_start,
        axis=1
    )

    # Convert classifier output to numeric for aggregation.
    df["is_start"] = pd.to_numeric(
        df["is_start"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # REVIEW REPORT
    # --------------------------------------------------------
    #
    # These are records where:
    #   laps = 0
    #   position_text = R
    #
    # The existing classifier may count them as starts.
    # We retain them for inspection rather than overriding
    # the existing classification.
    # --------------------------------------------------------

    laps = pd.to_numeric(
        df["laps"],
        errors="coerce"
    )

    position_text = (
        df["position_text"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    review = df[
        (laps == 0)
        & (position_text == "R")
    ].copy()

    review["review_reason"] = (
        "Zero laps with positionText=R; "
        "inspect original race evidence"
    )

    review["classifier_decision"] = review["is_start"].map({
        1: "COUNTED_AS_START",
        0: "NOT_COUNTED_AS_START"
    })

    # Keep only useful audit columns.
    review_columns = [
        "season",
        "round",
        "race_id",
        "driver_id",
        "driver_name",
        "constructorId",
        "grid",
        "position",
        "position_text",
        "laps",
        "status",
        "fastestLap",
        "fastestLapTime",
        "is_start",
        "classifier_decision",
        "review_reason",
    ]

    review = review[
        [col for col in review_columns if col in review.columns]
    ].copy()

    # --------------------------------------------------------
    # AGGREGATE BY SEASON AND DRIVER
    # --------------------------------------------------------

    counts = df.groupby(
        ["season", "driver_id"],
        as_index=False
    ).agg(
        entries=("is_start", "size"),

        actual_starts=("is_start", "sum"),

        not_counted_as_start=(
            "is_start",
            lambda s: (s == 0).sum()
        ),

        driver_name=("driver_name", "first"),
    )

    # Convert totals to integer columns.
    counts["entries"] = counts["entries"].astype(int)

    counts["actual_starts"] = (
        counts["actual_starts"].astype(int)
    )

    counts["not_counted_as_start"] = (
        counts["not_counted_as_start"].astype(int)
    )

    # Verify basic arithmetic.
    assert (
        counts["entries"]
        ==
        counts["actual_starts"]
        + counts["not_counted_as_start"]
    ).all(), "Start-count aggregation does not reconcile."

    return counts, review


# ============================================================
# 7. SAVE OUTPUT FILES
# ============================================================

def save_outputs(
    counts: pd.DataFrame,
    review: pd.DataFrame
):
    """
    Save historical actual-start counts and review records.

    Existing modern outputs are not overwritten.
    """

    output_dir = config.PROCESSED_DIR
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    counts_path = (
        output_dir
        / "historical_actual_starts_by_season_driver.csv"
    )

    review_path = (
        output_dir
        / "historical_start_classification_review.csv"
    )

    counts.to_csv(
        counts_path,
        index=False
    )

    review.to_csv(
        review_path,
        index=False
    )

    print("\n--- Saved files ---")
    print(f"Historical counts: {counts_path}")
    print(f"Review records:    {review_path}")


# ============================================================
# 8. VALIDATION AND SUMMARY
# ============================================================

def print_summary(
    counts: pd.DataFrame,
    review: pd.DataFrame
):
    """
    Print summary statistics to validate the result.
    """

    print("\n" + "=" * 70)
    print("HISTORICAL ACTUAL-START SUMMARY")
    print("=" * 70)

    print(
        f"\nHistorical season range: "
        f"{HISTORICAL_START}-{HISTORICAL_END}"
    )

    print(
        f"Season-driver pairs: {len(counts):,}"
    )

    print(
        f"Drivers with historical records: "
        f"{counts['driver_id'].nunique()}"
    )

    print(
        f"Total historical entries: "
        f"{counts['entries'].sum():,}"
    )

    print(
        f"Counted actual starts: "
        f"{counts['actual_starts'].sum():,}"
    )

    print(
        f"Not counted as starts: "
        f"{counts['not_counted_as_start'].sum():,}"
    )

    print(
        f"Zero-lap R records for review: "
        f"{len(review):,}"
    )

    print("\n--- Summary by season ---")

    season_summary = counts.groupby(
        "season"
    ).agg(
        total_drivers=("driver_id", "nunique"),
        total_entries=("entries", "sum"),
        total_actual_starts=("actual_starts", "sum"),
        not_counted_as_start=(
            "not_counted_as_start",
            "sum"
        ),
    )

    print(season_summary.to_string())

    print("\n--- Review records by driver ---")

    if not review.empty:
        print(
            review.groupby("driver_name")
            .size()
            .sort_values(ascending=False)
            .head(20)
            .to_string()
        )
    else:
        print("No zero-lap R records found.")

    print("\n" + "=" * 70)
    print("HISTORICAL CLASSIFICATION COMPLETE")
    print("=" * 70)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("HISTORICAL ACTUAL-START CLASSIFICATION")
    print(f"Historical period: {HISTORICAL_START}-{HISTORICAL_END}")
    print("=" * 70)

    # Load original source files.
    results, status, races, drivers = load_source_data()

    # Identify the 2014-2026 driver population.
    relevant_driver_ids = identify_modelling_drivers(
        results,
        races
    )

    # Extract relevant drivers' earlier race records.
    historical = load_historical_records(
        results,
        status,
        races,
        drivers,
        relevant_driver_ids
    )

    if historical.empty:
        raise ValueError(
            "No relevant historical records found. "
            "Check the source files and season filters."
        )

    # Classify the historical records.
    counts, review = classify_historical(
        historical
    )

    # Save separate historical outputs.
    save_outputs(
        counts,
        review
    )

    # Print validation summary.
    print_summary(
        counts,
        review
    )


if __name__ == "__main__":
    main()
