
"""
Build a verified qualifying-gap audit from the manually researched CSV.

What this script does:
1. Reads the 23 researched qualifying-gap cases.
2. Matches MISSING_QUALIFYING cases against results.csv.
3. Matches MISSING_RACE_RESULT cases against qualifying.csv.
4. Automatically derives raceId, round, and driverId.
5. Checks for unmatched and duplicate records.
6. Saves a verified audit CSV.

Important:
- Does NOT modify the original Kaggle CSV files.
- Does NOT modify the research CSV.
- Does NOT treat audit classifications as model features.
"""

from pathlib import Path
import re
import sys

import pandas as pd


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "kaggle"
PROCESSED_DIR = DATA_DIR / "processed"

RESEARCH_FILE = PROCESSED_DIR / "qualifying_gap_research.csv"

RESULTS_FILE = RAW_DIR / "results.csv"
QUALIFYING_FILE = RAW_DIR / "qualifying.csv"
RACES_FILE = RAW_DIR / "races.csv"
DRIVERS_FILE = RAW_DIR / "drivers.csv"

OUTPUT_FILE = PROCESSED_DIR / "qualifying_gap_verified_audit.csv"


# ------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------------------

def normalize_text(value):
    """Normalize names for safer matching."""
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()
    value = value.replace("&", "and")
    value = re.sub(r"[^a-z0-9]+", " ", value)

    return " ".join(value.split())


def normalize_driver_name(value):
    """
    Normalize driver names.

    The research CSV uses full names, while drivers.csv may
    contain separate forename and surname columns.
    """
    return normalize_text(value)


def load_csv(path):
    """Load a CSV and stop with a clear error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    return pd.read_csv(path)


def resolve_unique(mapping, key, description):
    """
    Return one matching ID.

    Raise an error if no match or multiple matches exist.
    This prevents the script from silently choosing the wrong
    driver or race.
    """
    matches = mapping.get(key, [])

    if len(matches) == 0:
        raise ValueError(f"No match found for {description}: {key}")

    if len(matches) > 1:
        raise ValueError(
            f"Multiple matches found for {description}: {key} -> {matches}"
        )

    return matches[0]


# ------------------------------------------------------------
# 3. LOAD SOURCE FILES
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("BUILDING VERIFIED QUALIFYING AUDIT")
    print("=" * 70)

    research = load_csv(RESEARCH_FILE)
    results = load_csv(RESULTS_FILE)
    qualifying = load_csv(QUALIFYING_FILE)
    races = load_csv(RACES_FILE)
    drivers = load_csv(DRIVERS_FILE)

    print("\nLoaded source files:")
    print(f"Research records: {len(research)}")
    print(f"Race results:     {len(results)}")
    print(f"Qualifying rows:  {len(qualifying)}")
    print(f"Races:            {len(races)}")
    print(f"Drivers:          {len(drivers)}")


    # --------------------------------------------------------
    # 4. VALIDATE REQUIRED COLUMNS
    # --------------------------------------------------------

    required_research = {
        "season",
        "race_name",
        "driver_name",
        "mismatch_type",
        "qualifying_participation",
        "qualifying_time_status",
        "missing_qualifying_reason",
        "reason_for_missing_qualifying",
        "stewards_permission",
        "assigned_grid_position",
        "actual_start_location",
        "race_start_status",
        "source_reference",
        "confidence",
    }

    required_results = {"raceId", "driverId"}
    required_qualifying = {"raceId", "driverId"}
    required_races = {"raceId", "year", "round", "name"}
    required_drivers = {"driverId", "forename", "surname"}

    checks = [
        (research, required_research, "research CSV"),
        (results, required_results, "results.csv"),
        (qualifying, required_qualifying, "qualifying.csv"),
        (races, required_races, "races.csv"),
        (drivers, required_drivers, "drivers.csv"),
    ]

    for dataframe, required, label in checks:
        missing = required - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"{label} is missing required columns: {sorted(missing)}"
            )

    if research.empty:
        raise ValueError("Research CSV is empty.")

    if research["mismatch_type"].isna().any():
        raise ValueError("Some research rows have no mismatch_type.")

    allowed_types = {"MISSING_QUALIFYING", "MISSING_RACE_RESULT"}

    unexpected_types = (
        set(research["mismatch_type"].astype(str).str.strip())
        - allowed_types
    )

    if unexpected_types:
        raise ValueError(
            f"Unexpected mismatch_type values: {unexpected_types}"
        )


    # --------------------------------------------------------
    # 5. BUILD DRIVER LOOKUP
    # --------------------------------------------------------

    drivers = drivers.copy()

    drivers["normalized_driver_name"] = (
        drivers["forename"].fillna("").astype(str)
        + " "
        + drivers["surname"].fillna("").astype(str)
    ).map(normalize_driver_name)

    driver_lookup = {}

    for _, row in drivers.iterrows():
        key = row["normalized_driver_name"]
        driver_lookup.setdefault(key, []).append(int(row["driverId"]))


    # --------------------------------------------------------
    # 6. BUILD RACE LOOKUP
    # --------------------------------------------------------

    races = races.copy()

    races["year"] = pd.to_numeric(races["year"], errors="coerce")
    races["round"] = pd.to_numeric(races["round"], errors="coerce")
    races["normalized_race_name"] = races["name"].map(normalize_text)

    # A small alias map handles common naming differences.
    # Matching still requires exactly one race in the season.
    race_aliases = {
        "malaysian grand prix": "malaysian grand prix",
        "bahrain grand prix": "bahrain grand prix",
        "canadian grand prix": "canadian grand prix",
        "russian grand prix": "russian grand prix",
        "british grand prix": "british grand prix",
        "belgian grand prix": "belgian grand prix",
        "italian grand prix": "italian grand prix",
        "mexican grand prix": "mexican grand prix",
        "azerbaijan grand prix": "azerbaijan grand prix",
        "chinese grand prix": "chinese grand prix",
        "monaco grand prix": "monaco grand prix",
        "sao paulo grand prix": "sao paulo grand prix",
        "abu dhabi grand prix": "abu dhabi grand prix",
        "australian grand prix": "australian grand prix",
        "spanish grand prix": "spanish grand prix",
    }

    # Map each race name and season to its raceId.
    race_lookup = {}

    for _, row in races.iterrows():
        if pd.isna(row["year"]) or pd.isna(row["raceId"]):
            continue

        key = (
            int(row["year"]),
            row["normalized_race_name"],
        )

        race_lookup.setdefault(key, []).append(
            {
                "raceId": int(row["raceId"]),
                "round": int(row["round"]),
                "official_name": row["name"],
            }
        )


    # --------------------------------------------------------
    # 7. PREPARE SOURCE TABLES
    # --------------------------------------------------------

    results = results.copy()
    qualifying = qualifying.copy()

    results["raceId"] = pd.to_numeric(results["raceId"], errors="coerce")
    results["driverId"] = pd.to_numeric(results["driverId"], errors="coerce")

    qualifying["raceId"] = pd.to_numeric(
        qualifying["raceId"], errors="coerce"
    )
    qualifying["driverId"] = pd.to_numeric(
        qualifying["driverId"], errors="coerce"
    )

    races["raceId"] = pd.to_numeric(races["raceId"], errors="coerce")

    
    # --------------------------------------------------------
    # Check duplicates only in the seasons relevant to this
    # research audit: 2014–2026.
    #
    # Older historical records may contain multiple entries
    # for a driver in the same event. Those records are outside
    # our current training and audit period.
    # --------------------------------------------------------

    relevant_race_ids = set(
        races.loc[
            races["year"].between(2014, 2026),
            "raceId"
        ].dropna().astype(int)
    )

    recent_results = results[
        results["raceId"].isin(relevant_race_ids)
    ]

    recent_qualifying = qualifying[
        qualifying["raceId"].isin(relevant_race_ids)
    ]

    if recent_results.duplicated(["raceId", "driverId"]).any():
        raise ValueError(
            "Duplicate raceId + driverId combinations in "
            "2014–2026 results.csv."
        )

    if recent_qualifying.duplicated(["raceId", "driverId"]).any():
        raise ValueError(
            "Duplicate raceId + driverId combinations in "
            "2014–2026 qualifying.csv."
        )

    print("\nModern-season duplicate validation:")
    print("Results duplicates (2014–2026):",
          recent_results.duplicated(["raceId", "driverId"]).sum())
    print("Qualifying duplicates (2014–2026):",
          recent_qualifying.duplicated(["raceId", "driverId"]).sum())



    # --------------------------------------------------------
    # 8. MATCH EACH RESEARCH RECORD
    # --------------------------------------------------------

    verified_rows = []
    errors = []

    for index, row in research.iterrows():

        season = int(row["season"])
        driver_name = normalize_driver_name(row["driver_name"])
        race_name = normalize_text(row["race_name"])

        mismatch_type = str(row["mismatch_type"]).strip()

        try:
            # Resolve the driver ID.
            driver_id = resolve_unique(
                driver_lookup,
                driver_name,
                "driver name",
            )

            # Resolve the race name.
            # Try the supplied race name first, then the common
            # Grand Prix naming convention.
            race_candidates = [
                race_name,
                f"{race_name} grand prix",
            ]

            alias_key = race_aliases.get(
                f"{race_name} grand prix",
                None,
            )

            if alias_key:
                race_candidates.append(alias_key)

            matching_races = []

            for candidate in dict.fromkeys(race_candidates):
                matching_races = race_lookup.get(
                    (season, candidate),
                    [],
                )

                if matching_races:
                    break

            if len(matching_races) == 0:
                raise ValueError(
                    f"Race not found: {season} {row['race_name']}"
                )

            if len(matching_races) > 1:
                raise ValueError(
                    f"Ambiguous race match: {season} {row['race_name']}"
                )

            race_info = matching_races[0]
            race_id = race_info["raceId"]

            # Select the correct raw source based on mismatch type.
            if mismatch_type == "MISSING_QUALIFYING":
                source = results
                expected_absent = qualifying

            else:
                source = qualifying
                expected_absent = results

            source_match = source[
                (source["raceId"] == race_id)
                & (source["driverId"] == driver_id)
            ]

            absent_match = expected_absent[
                (expected_absent["raceId"] == race_id)
                & (expected_absent["driverId"] == driver_id)
            ]

            if len(source_match) != 1:
                raise ValueError(
                    f"Expected one source record, found {len(source_match)}"
                )

            if len(absent_match) != 0:
                raise ValueError(
                    "The supposedly missing record exists in the other dataset."
                )

            # Preserve every research column and add derived IDs.
            output_row = row.to_dict()

            output_row["raceId"] = race_id
            output_row["round"] = race_info["round"]
            output_row["driverId"] = driver_id
            output_row["official_race_name"] = race_info["official_name"]

            output_row["source_dataset"] = (
                "results.csv"
                if mismatch_type == "MISSING_QUALIFYING"
                else "qualifying.csv"
            )

            output_row["source_record_verified"] = True
            output_row["opposite_record_absent_verified"] = True

            verified_rows.append(output_row)

        except Exception as error:
            errors.append(
                {
                    "research_row": index + 2,
                    "season": season,
                    "race_name": row["race_name"],
                    "driver_name": row["driver_name"],
                    "mismatch_type": mismatch_type,
                    "error": str(error),
                }
            )


    # --------------------------------------------------------
    # 9. CHECK MATCHING RESULTS
    # --------------------------------------------------------

    verified = pd.DataFrame(verified_rows)

    print("\n" + "=" * 70)
    print("MATCHING SUMMARY")
    print("=" * 70)

    print(f"Research records: {len(research)}")
    print(f"Successfully matched: {len(verified)}")
    print(f"Unmatched records: {len(errors)}")

    if not verified.empty:
        print("\nMismatch type counts:")
        print(verified["mismatch_type"].value_counts().to_string())

        duplicate_count = verified.duplicated(
            ["raceId", "driverId", "mismatch_type"]
        ).sum()

        print(f"\nDuplicate audit matches: {duplicate_count}")

    else:
        duplicate_count = 0

    if errors:
        error_file = PROCESSED_DIR / "qualifying_gap_audit_errors.csv"

        pd.DataFrame(errors).to_csv(error_file, index=False)

        print(f"\nErrors saved to: {error_file}")

        for error in errors:
            print(
                f"- {error['season']} {error['race_name']} "
                f"{error['driver_name']}: {error['error']}"
            )


    # --------------------------------------------------------
    # 10. FINAL VALIDATION
    # --------------------------------------------------------

    expected_total = 23
    expected_missing_qualifying = 22
    expected_missing_result = 1

    actual_missing_qualifying = (
        int((verified["mismatch_type"] == "MISSING_QUALIFYING").sum())
        if not verified.empty else 0
    )

    actual_missing_result = (
        int((verified["mismatch_type"] == "MISSING_RACE_RESULT").sum())
        if not verified.empty else 0
    )

    validation_passed = (
        len(research) == expected_total
        and len(verified) == expected_total
        and len(errors) == 0
        and actual_missing_qualifying == expected_missing_qualifying
        and actual_missing_result == expected_missing_result
        and duplicate_count == 0
    )

    if validation_passed:
        verified.to_csv(OUTPUT_FILE, index=False)

        print("\n" + "=" * 70)
        print("VALIDATION PASSED")
        print("=" * 70)

        print(f"Verified audit saved to:\n{OUTPUT_FILE}")
        print("\nThe original Kaggle files and research CSV were not modified.")

    else:
        print("\n" + "=" * 70)
        print("VALIDATION FAILED")
        print("=" * 70)

        print("The verified output was NOT saved.")
        print("Review the errors above before continuing.")

        sys.exit(1)


if __name__ == "__main__":
    main()
