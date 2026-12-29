
"""
combine_actual_starts.py
========================

Combines historical and modern actual-start datasets.

Historical period: 2000-2013
Modern period:     2014-2026

The script:
1. Loads both previously generated CSV files.
2. Standardizes their columns.
3. Combines the records.
4. Validates season ranges and duplicate records.
5. Checks that entries = actual starts + not counted as starts.
6. Saves one unified dataset.

Run:
    python scripts/combine_actual_starts.py
"""

from pathlib import Path
import sys

import pandas as pd


# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config


# ------------------------------------------------------------
# 2. INPUT AND OUTPUT FILES
# ------------------------------------------------------------

HISTORICAL_PATH = (
    config.PROCESSED_DIR /
    "historical_actual_starts_by_season_driver.csv"
)

MODERN_PATH = (
    config.PROCESSED_DIR /
    "actual_starts_by_season_driver.csv"
)

OUTPUT_PATH = (
    config.PROCESSED_DIR /
    "all_actual_starts_by_season_driver.csv"
)


# These are the columns we want in the unified dataset.
# meets_threshold is intentionally excluded.
REQUIRED_COLUMNS = [
    "season",
    "driver_id",
    "driver_name",
    "entries",
    "actual_starts",
    "not_counted_as_start",
]


# ------------------------------------------------------------
# 3. LOAD AND STANDARDIZE EACH DATASET
# ------------------------------------------------------------

def load_and_standardize(path: Path, dataset_name: str) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f"{dataset_name} file not found: {path}"
        )

    df = pd.read_csv(path)

    print(f"\nLoaded {dataset_name}: {len(df)} rows")

    # Check that every required column exists.
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing_columns}"
        )

    # Keep only the common columns.
    df = df[REQUIRED_COLUMNS].copy()

    # Ensure numeric fields have consistent types.
    numeric_columns = [
        "season",
        "driver_id",
        "entries",
        "actual_starts",
        "not_counted_as_start",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="raise")

        # These fields should be whole numbers.
        if df[col].isna().any():
            raise ValueError(
                f"{dataset_name}: missing values found in {col}"
            )

        if not (df[col] % 1 == 0).all():
            raise ValueError(
                f"{dataset_name}: non-integer values found in {col}"
            )

        df[col] = df[col].astype("int64")

    # Normalize driver names as strings.
    df["driver_name"] = df["driver_name"].astype("string").str.strip()

    if df["driver_name"].isna().any() or (df["driver_name"] == "").any():
        raise ValueError(
            f"{dataset_name}: missing driver names found"
        )

    return df


# ------------------------------------------------------------
# 4. VALIDATE EACH INPUT DATASET
# ------------------------------------------------------------

def validate_dataset(df: pd.DataFrame, dataset_name: str):

    # No duplicate driver-season combinations.
    duplicates = df.duplicated(
        subset=["season", "driver_id"],
        keep=False
    )

    if duplicates.any():
        raise ValueError(
            f"{dataset_name}: duplicate season-driver records found:\n"
            + df[duplicates].to_string(index=False)
        )

    # Each entry must be either counted as a start or not counted.
    invalid = df[
        df["entries"] != (
            df["actual_starts"] + df["not_counted_as_start"]
        )
    ]

    if not invalid.empty:
        raise ValueError(
            f"{dataset_name}: entry arithmetic failed:\n"
            + invalid.to_string(index=False)
        )

    # Counts cannot be negative.
    count_columns = [
        "entries",
        "actual_starts",
        "not_counted_as_start",
    ]

    if (df[count_columns] < 0).any().any():
        raise ValueError(
            f"{dataset_name}: negative counts found"
        )

    # Actual starts cannot exceed entries.
    if (df["actual_starts"] > df["entries"]).any():
        raise ValueError(
            f"{dataset_name}: actual starts exceed entries"
        )

    print(f"{dataset_name}: validation passed")


# ------------------------------------------------------------
# 5. MAIN COMBINATION PROCESS
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("COMBINING HISTORICAL AND MODERN ACTUAL STARTS")
    print("=" * 70)

    # Load both datasets.
    historical = load_and_standardize(
        HISTORICAL_PATH,
        "Historical dataset"
    )

    modern = load_and_standardize(
        MODERN_PATH,
        "Modern dataset"
    )

    # Validate the original datasets before combining.
    validate_dataset(historical, "Historical dataset")
    validate_dataset(modern, "Modern dataset")

    # Check that the two time periods are separate.
    if historical["season"].max() >= modern["season"].min():
        raise ValueError(
            "Historical and modern season ranges overlap."
        )

    if historical["season"].min() != 2000:
        raise ValueError("Unexpected historical starting season.")

    if historical["season"].max() != 2013:
        raise ValueError("Unexpected historical ending season.")

    if modern["season"].min() != 2014:
        raise ValueError("Unexpected modern starting season.")

    if modern["season"].max() != 2026:
        raise ValueError("Unexpected modern ending season.")

    # Combine rows without changing their classification.
    combined = pd.concat(
        [historical, modern],
        ignore_index=True
    )

    # Sort chronologically and by driver ID.
    combined = combined.sort_values(
        ["season", "driver_id"]
    ).reset_index(drop=True)

    # Validate the combined dataset.
    validate_dataset(combined, "Combined dataset")

    # Verify expected totals.
    expected_entries = (
        historical["entries"].sum() +
        modern["entries"].sum()
    )

    expected_starts = (
        historical["actual_starts"].sum() +
        modern["actual_starts"].sum()
    )

    expected_not_counted = (
        historical["not_counted_as_start"].sum() +
        modern["not_counted_as_start"].sum()
    )

    assert combined["entries"].sum() == expected_entries
    assert combined["actual_starts"].sum() == expected_starts
    assert (
        combined["not_counted_as_start"].sum()
        == expected_not_counted
    )

    # Verify that no driver-season combinations were lost.
    assert len(combined) == len(historical) + len(modern)

    # Save the unified dataset.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    combined.to_csv(OUTPUT_PATH, index=False)

    # --------------------------------------------------------
    # 6. FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("COMBINED ACTUAL-START DATASET SUMMARY")
    print("=" * 70)

    print("Output:", OUTPUT_PATH)

    print("\nSeason range:",
          combined["season"].min(),
          "-",
          combined["season"].max())

    print("Total season-driver rows:", len(combined))
    print("Unique drivers:", combined["driver_id"].nunique())

    print("Total entries:", combined["entries"].sum())
    print("Actual starts:", combined["actual_starts"].sum())

    print(
        "Not counted as starts:",
        combined["not_counted_as_start"].sum()
    )

    print("\n--- Summary by period ---")

    print(
        combined.assign(
            period=combined["season"].apply(
                lambda year: (
                    "Historical (2000-2013)"
                    if year <= 2013
                    else "Modern (2014-2026)"
                )
            )
        ).groupby("period").agg(
            season_driver_rows=("driver_id", "size"),
            unique_drivers=("driver_id", "nunique"),
            total_entries=("entries", "sum"),
            actual_starts=("actual_starts", "sum"),
            not_counted_as_start=(
                "not_counted_as_start", "sum"
            ),
        ).to_string()
    )

    print("\n--- First 5 rows ---")
    print(combined.head().to_string(index=False))

    print("\n--- Last 5 rows ---")
    print(combined.tail().to_string(index=False))

    print("\n" + "=" * 70)
    print("COMBINATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
