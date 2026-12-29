
"""
Classify and prepare missing qualifying records for historical research.

Purpose:
1. Find race-result records without matching qualifying records.
2. Attach useful historical information from the original CSV files.
3. Separate previously investigated 2014 Abu Dhabi exclusions.
4. Create a research queue for the remaining 20 records.
5. Provide blank fields for evidence-based manual classification.

IMPORTANT:
This script does NOT guess why a qualifying record is missing.
Race status and grid position are clues, not proof of qualifying status.
Original Kaggle CSV files are never modified.
"""

from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

KAGGLE_DIR = PROJECT_ROOT / "data" / "raw" / "kaggle"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

START_YEAR = 2014
END_YEAR = 2026


# These two cases have already been investigated as qualifying
# exclusions at the 2014 Abu Dhabi Grand Prix.
#
# We exclude them from the remaining research queue, but retain
# them in the complete audit file.
#
# Their final classification should still be supported by
# authoritative historical evidence in the research record.

PREVIOUSLY_IDENTIFIED_CASES = {
    (2014, "Abu Dhabi Grand Prix", "Daniel Ricciardo"),
    (2014, "Abu Dhabi Grand Prix", "Sebastian Vettel"),
}


# ============================================================
# 2. LOAD ORIGINAL CSV FILES
# ============================================================

def load_csv(filename: str) -> pd.DataFrame:
    """Load one CSV file and raise a clear error if it is missing."""

    file_path = KAGGLE_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing required file: {file_path}"
        )

    dataframe = pd.read_csv(file_path)

    print(f"Loaded {filename}: {len(dataframe):,} rows")

    return dataframe


def load_data() -> dict:
    """Load all source files required for the investigation."""

    data = {
        "results": load_csv("results.csv"),
        "qualifying": load_csv("qualifying.csv"),
        "races": load_csv("races.csv"),
        "drivers": load_csv("drivers.csv"),
        "constructors": load_csv("constructors.csv"),
        "statuses": load_csv("status.csv"),
    }

    # Circuit information is useful for researching individual
    # race weekends. It is optional because the core investigation
    # can still run without circuits.csv.
    circuits_path = KAGGLE_DIR / "circuits.csv"

    if circuits_path.exists():
        data["circuits"] = pd.read_csv(circuits_path)
        print(
            f"Loaded circuits.csv: "
            f"{len(data['circuits']):,} rows"
        )
    else:
        data["circuits"] = None
        print("circuits.csv not found; circuit names will be unavailable.")

    return data


# ============================================================
# 3. IDENTIFY RESULT RECORDS WITHOUT QUALIFYING RECORDS
# ============================================================

def find_missing_qualifying(
    results: pd.DataFrame,
    qualifying: pd.DataFrame,
    races: pd.DataFrame,
) -> pd.DataFrame:
    """
    Find drivers who have a race-result record but no matching
    qualifying record.

    A match is based on raceId + driverId.
    """

    # Identify the race IDs belonging to our modelling period.
    relevant_races = races[
        races["year"].between(START_YEAR, END_YEAR)
    ]["raceId"]

    # Restrict both datasets to the same seasons.
    results_period = results[
        results["raceId"].isin(relevant_races)
    ].copy()

    qualifying_period = qualifying[
        qualifying["raceId"].isin(relevant_races)
    ].copy()

    # A driver should appear at most once per race in each dataset.
    result_keys = results_period[
        ["raceId", "driverId"]
    ].drop_duplicates()

    qualifying_keys = qualifying_period[
        ["raceId", "driverId"]
    ].drop_duplicates()

    # Find result records with no matching qualifying key.
    comparison = result_keys.merge(
        qualifying_keys,
        on=["raceId", "driverId"],
        how="left",
        indicator=True,
        validate="one_to_one",
    )

    missing_keys = comparison[
        comparison["_merge"] == "left_only"
    ][["raceId", "driverId"]]

    missing_records = results_period.merge(
        missing_keys,
        on=["raceId", "driverId"],
        how="inner",
        validate="one_to_one",
    )

    return missing_records


# ============================================================
# 4. ATTACH HUMAN-READABLE INFORMATION
# ============================================================

def attach_information(
    missing: pd.DataFrame,
    races: pd.DataFrame,
    drivers: pd.DataFrame,
    constructors: pd.DataFrame,
    statuses: pd.DataFrame,
    circuits: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Attach race, driver, constructor, status and optional circuit
    information.

    Only required lookup columns are selected. This avoids
    duplicate columns such as source_x and source_y.
    """

    output = missing.copy()

    # --------------------------------------------------------
    # Race information
    # --------------------------------------------------------

    race_columns = [
        "raceId",
        "year",
        "round",
        "name",
        "date",
        "circuitId",
    ]

    race_columns = [
        column for column in race_columns
        if column in races.columns
    ]

    race_lookup = races[race_columns].rename(
        columns={"name": "race_name"}
    )

    output = output.merge(
        race_lookup,
        on="raceId",
        how="left",
        validate="many_to_one",
    )

    # --------------------------------------------------------
    # Driver information
    # --------------------------------------------------------

    driver_columns = [
        "driverId",
        "code",
        "forename",
        "surname",
    ]

    driver_columns = [
        column for column in driver_columns
        if column in drivers.columns
    ]

    driver_lookup = drivers[driver_columns].rename(
        columns={
            "forename": "first_name",
            "surname": "last_name",
        }
    )

    output = output.merge(
        driver_lookup,
        on="driverId",
        how="left",
        validate="many_to_one",
    )

    output["driver_name"] = (
        output["first_name"].fillna("")
        + " "
        + output["last_name"].fillna("")
    ).str.strip()

    # --------------------------------------------------------
    # Constructor information
    # --------------------------------------------------------

    constructor_columns = [
        "constructorId",
        "name",
    ]

    constructor_columns = [
        column for column in constructor_columns
        if column in constructors.columns
    ]

    constructor_lookup = constructors[
        constructor_columns
    ].rename(
        columns={"name": "constructor_name"}
    )

    output = output.merge(
        constructor_lookup,
        on="constructorId",
        how="left",
        validate="many_to_one",
    )

    # --------------------------------------------------------
    # Race status information
    # --------------------------------------------------------

    status_lookup = statuses[
        ["statusId", "status"]
    ].rename(
        columns={"status": "status_description"}
    )

    output = output.merge(
        status_lookup,
        on="statusId",
        how="left",
        validate="many_to_one",
    )

    # --------------------------------------------------------
    # Optional circuit information
    # --------------------------------------------------------

    if circuits is not None and "circuitId" in circuits.columns:

        circuit_columns = [
            "circuitId",
            "name",
            "location",
            "country",
        ]

        circuit_columns = [
            column for column in circuit_columns
            if column in circuits.columns
        ]

        circuit_lookup = circuits[
            circuit_columns
        ].rename(
            columns={
                "name": "circuit_name",
                "location": "circuit_location",
                "country": "circuit_country",
            }
        )

        output = output.merge(
            circuit_lookup,
            on="circuitId",
            how="left",
            validate="many_to_one",
        )

    else:
        output["circuit_name"] = pd.NA
        output["circuit_location"] = pd.NA
        output["circuit_country"] = pd.NA

    return output


# ============================================================
# 5. ADD RESEARCH HINTS
# ============================================================

def add_research_hints(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add clues that help a researcher investigate each record.

    These hints are NOT final classifications.
    """

    output = data.copy()

    # A grid value of zero may indicate no starting grid position
    # was recorded. It does not prove the driver missed qualifying.
    output["grid_is_zero"] = output["grid"].eq(0)

    # A missing race finishing position may indicate retirement,
    # non-classification or another result condition.
    output["race_position_missing"] = output["position"].isna()

    # A driver with zero race laps did not complete a race lap.
    # This says nothing definitive about qualifying participation.
    output["zero_race_laps"] = output["laps"].eq(0)

    # Keep race status as a descriptive clue only.
    output["race_status_clue"] = output[
        "status_description"
    ]

    # Mark previously investigated cases.
    output["previously_identified_case"] = output.apply(
        lambda row: (
            row["year"],
            row["race_name"],
            row["driver_name"],
        ) in PREVIOUSLY_IDENTIFIED_CASES,
        axis=1,
    )

    # Explain what the researcher should do next.
    output["research_required"] = (
        ~output["previously_identified_case"]
    )

    output["initial_review_hint"] = output.apply(
        generate_review_hint,
        axis=1,
    )

    return output


def generate_review_hint(row: pd.Series) -> str:
    """
    Generate a neutral investigation hint.

    This function deliberately avoids deciding why a record
    is missing.
    """

    hints = []

    if row["grid_is_zero"]:
        hints.append(
            "Grid is zero; investigate whether a grid position "
            "was assigned."
        )

    if row["zero_race_laps"]:
        hints.append(
            "Zero race laps; investigate DNS, withdrawal or "
            "other race-start circumstances."
        )

    if row["race_position_missing"]:
        hints.append(
            "Race finishing position is missing; inspect the "
            "official race classification."
        )

    if not hints:
        hints.append(
            "Driver has a race result despite no matching "
            "qualifying record; investigate the qualifying "
            "classification and source coverage."
        )

    return " ".join(hints)


# ============================================================
# 6. CREATE RESEARCH FIELDS
# ============================================================

def add_research_fields(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add blank columns for manual research.

    Researchers must fill these using reliable historical sources.
    """

    output = data.copy()

    research_columns = {
        "verified_classification": "",
        "reason_for_missing_qualifying": "",
        "official_source_url": "",
        "secondary_source_url": "",
        "source_publication_date": "",
        "evidence_quote_or_summary": "",
        "researcher_notes": "",
        "confidence": "",
        "reviewed_by": "",
        "review_date": "",
    }

    for column, default_value in research_columns.items():
        output[column] = default_value

    return output


# ============================================================
# 7. SELECT THE MOST USEFUL OUTPUT COLUMNS
# ============================================================

def prepare_output_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Arrange columns in a useful order for manual review."""

    preferred_columns = [
        # Race identification
        "year",
        "round",
        "race_name",
        "date",
        "circuit_name",
        "circuit_location",
        "circuit_country",

        # Driver and constructor identification
        "driverId",
        "driver_name",
        "code",
        "constructor_name",

        # Race result information
        "position",
        "positionText",
        "grid",
        "laps",
        "points",
        "statusId",
        "status_description",

        # Investigation clues
        "grid_is_zero",
        "race_position_missing",
        "zero_race_laps",
        "race_status_clue",
        "initial_review_hint",

        # Research tracking
        "previously_identified_case",
        "research_required",
        "verified_classification",
        "reason_for_missing_qualifying",
        "official_source_url",
        "secondary_source_url",
        "source_publication_date",
        "evidence_quote_or_summary",
        "researcher_notes",
        "confidence",
        "reviewed_by",
        "review_date",
    ]

    available_columns = [
        column for column in preferred_columns
        if column in data.columns
    ]

    return data[available_columns].copy()


# ============================================================
# 8. MAIN PROGRAM
# ============================================================

def main():

    print("\n" + "=" * 75)
    print("QUALIFYING GAP CLASSIFICATION PREPARATION")
    print("=" * 75)

    # Load original datasets.
    data = load_data()

    # Find all result records without qualifying records.
    missing = find_missing_qualifying(
        results=data["results"],
        qualifying=data["qualifying"],
        races=data["races"],
    )

    print("\nMissing qualifying records found:", len(missing))

    # Attach readable information.
    detailed = attach_information(
        missing=missing,
        races=data["races"],
        drivers=data["drivers"],
        constructors=data["constructors"],
        statuses=data["statuses"],
        circuits=data["circuits"],
    )

    # Add neutral investigation hints.
    detailed = add_research_hints(detailed)

    # Add fields for the researcher.
    detailed = add_research_fields(detailed)

    # Arrange output columns.
    audit = prepare_output_columns(detailed)

    # Separate the 20 remaining cases.
    research_queue = audit[
        audit["research_required"]
    ].copy()

    # Keep previously investigated cases available separately.
    previously_identified = audit[
        audit["previously_identified_case"]
    ].copy()

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("VALIDATION")
    print("=" * 75)

    print("Total missing qualifying records:", len(audit))
    print("Previously identified cases:", len(previously_identified))
    print("Cases requiring further research:", len(research_queue))

    if len(audit) != 22:
        print(
            "\nWARNING: Expected 22 missing qualifying records "
            "based on the previous investigation."
        )

    if len(previously_identified) != 2:
        print(
            "\nWARNING: Expected 2 previously identified "
            "2014 Abu Dhabi cases."
        )

    if len(research_queue) != 20:
        print(
            "\nWARNING: Expected 20 remaining research cases."
        )

    # Check that each race-driver combination is unique.
    duplicate_count = audit.duplicated(
        subset=["year", "round", "driverId"]
    ).sum()

    print("Duplicate race-driver records:", duplicate_count)

    if duplicate_count > 0:
        raise ValueError(
            "Duplicate race-driver records detected. "
            "Investigate before using these files."
        )

    # --------------------------------------------------------
    # SAVE OUTPUT FILES
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_path = (
        OUTPUT_DIR / "qualifying_gap_full_audit.csv"
    )

    research_path = (
        OUTPUT_DIR / "qualifying_gap_research_queue.csv"
    )

    previous_path = (
        OUTPUT_DIR / "qualifying_gap_previously_identified.csv"
    )

    audit.to_csv(
        audit_path,
        index=False,
    )

    research_queue.to_csv(
        research_path,
        index=False,
    )

    previously_identified.to_csv(
        previous_path,
        index=False,
    )

    # --------------------------------------------------------
    # DISPLAY RESEARCH QUEUE
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("REMAINING RESEARCH CASES")
    print("=" * 75)

    display_columns = [
        "year",
        "round",
        "race_name",
        "driver_name",
        "constructor_name",
        "grid",
        "laps",
        "status_description",
        "initial_review_hint",
    ]

    print(
        research_queue[display_columns]
        .sort_values(
            ["year", "round", "driver_name"]
        )
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("FILES SAVED SUCCESSFULLY")
    print("=" * 75)

    print(f"\nFull audit:\n{audit_path}")
    print(f"\nResearch queue:\n{research_path}")
    print(f"\nPreviously identified cases:\n{previous_path}")

    print(
        "\nIMPORTANT: These files are research preparation "
        "outputs, not final classifications."
    )

    print("\nInvestigation preparation completed.")


# ============================================================
# 9. EXECUTE SCRIPT
# ============================================================

if __name__ == "__main__":
    main()
