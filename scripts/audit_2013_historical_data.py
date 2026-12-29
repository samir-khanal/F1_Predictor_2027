
"""
Audit historical F1 source data for the 2014 feature-building phase.

Seasons audited:
    2012: S-2 historical data
    2013: S-1 historical data

Purpose:
    1. Check race-result and race-round coverage.
    2. Check duplicate race-driver records.
    3. Inspect missing values and status distributions.
    4. Reuse the project's existing actual-start classifier.
    5. Audit 2013 qualifying/result mismatches.
    6. Validate constructor lineage mappings.
    7. Validate 2013 engine relationship mappings.
    8. Reconcile constructor points against final standings.
    9. Report drivers' historical constructor participation.

This script is inspection-only:
    - It does not modify raw Kaggle files.
    - It does not build model features.
    - It does not assign pre-season rosters.
    - It does not guess missing metadata.
"""

from pathlib import Path
import sys

import pandas as pd

# Make sure the project root is importable when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    load_results,
    load_qualifying,
    load_races,
    load_constructor_standings,
)

from scripts.build_actual_starts import is_actual_start

from config import (
    CONSTRUCTOR_LINEAGE_CSV,
    ENGINE_RELATIONSHIPS_CSV,
)


# ============================================================
# 1. SETTINGS
# ============================================================

SEASONS = [2012, 2013]

# The 2013 qualifying comparison is needed for the 2014 S-1
# qualifying-related features.
QUALIFYING_AUDIT_SEASON = 2013

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "historical_2012_2013_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. GENERAL HELPER FUNCTIONS
# ============================================================

def print_section(title):
    """Print a clearly separated terminal section."""
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require_columns(df, required_columns, dataset_name):
    """
    Stop the audit if required columns are missing.

    This prevents the script from silently performing an incomplete
    validation because a source column was renamed or omitted.
    """
    missing = sorted(set(required_columns) - set(df.columns))

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def save_report(df, filename):
    """Save an audit table and print its destination."""
    output_path = OUTPUT_DIR / filename
    df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    return output_path


def safe_numeric(series):
    """Convert a pandas Series to numeric without raising on bad values."""
    return pd.to_numeric(series, errors="coerce")


# ============================================================
# 3. LOAD SOURCE DATA
# ============================================================

print_section("LOADING HISTORICAL SOURCE DATA")

results_by_season = {}

for season in SEASONS:
    results = load_results(
        season_start=season,
        season_end=season,
    )

    if results.empty:
        raise ValueError(f"No race-result records loaded for {season}.")

    results_by_season[season] = results

    print(f"{season} race-result rows: {len(results):,}")


qualifying = load_qualifying(
    season_start=QUALIFYING_AUDIT_SEASON,
    season_end=QUALIFYING_AUDIT_SEASON,
)

races = load_races()

require_columns(
    races,
    ["race_id", "season", "round"],
    "Race data",
)

require_columns(
    qualifying,
    ["race_id", "driver_id", "season", "round","qualifying_position","q1","q2","q3",],
    "2013 qualifying data",
)

print(f"2013 qualifying rows: {len(qualifying):,}")


# ============================================================
# 4. LOAD AND VALIDATE METADATA
# ============================================================

print_section("LOADING CONSTRUCTOR AND ENGINE METADATA")

lineage = pd.read_csv(CONSTRUCTOR_LINEAGE_CSV)
engines = pd.read_csv(ENGINE_RELATIONSHIPS_CSV)

require_columns(
    lineage,
    [
        "season",
        "constructor_id",
        "canonical_team_id",
        "constructor_name_kaggle",
    ],
    "Constructor lineage metadata",
)

require_columns(
    engines,
    [
        "season",
        "canonical_team_id",
        "engine_supplier",
        "engine_relationship",
        "works_team_flag",
    ],
    "Engine relationship metadata",
)

# Metadata keys must uniquely identify one record.
lineage_duplicates = lineage.duplicated(
    subset=["season", "constructor_id"],
    keep=False,
)

engine_duplicates = engines.duplicated(
    subset=["season", "canonical_team_id"],
    keep=False,
)

print(f"Duplicate lineage keys: {lineage_duplicates.sum()}")
print(f"Duplicate engine keys: {engine_duplicates.sum()}")

if lineage_duplicates.any():
    raise ValueError("Duplicate constructor lineage keys found.")

if engine_duplicates.any():
    raise ValueError("Duplicate engine relationship keys found.")


# ============================================================
# 5. RACE-RESULT COMPLETENESS AND DUPLICATES
# ============================================================

print_section("RACE-RESULT COMPLETENESS AND DUPLICATE AUDIT")

season_summaries = []
round_summaries = []
duplicate_records = []
missing_value_records = []
status_records = []

for season, results in results_by_season.items():

    require_columns(
        results,
        [
            "season",
            "round",
            "race_id",
            "driver_id",
            "constructor_id",
            "points",
            "laps",
            "position_text",
            "status",
        ],
        f"{season} race results",
    )

    # Check whether every race round has race-result records.
    season_races = races[races["season"] == season].copy()

    result_race_ids = set(results["race_id"].dropna())
    scheduled_race_ids = set(season_races["race_id"].dropna())

    missing_race_ids = sorted(scheduled_race_ids - result_race_ids)
    unexpected_race_ids = sorted(result_race_ids - scheduled_race_ids)

    # Check duplicate race-driver pairs.
    duplicate_mask = results.duplicated(
        subset=["race_id", "driver_id"],
        keep=False,
    )

    duplicates = results.loc[duplicate_mask].copy()

    if not duplicates.empty:
        duplicates["audit_season"] = season
        duplicate_records.append(duplicates)

    # Check missing values in important source columns.
    important_columns = [
        "race_id",
        "driver_id",
        "constructor_id",
        "points",
        "laps",
        "position_text",
        "status",
    ]

    for column in important_columns:
        missing_value_records.append({
            "season": season,
            "column": column,
            "missing_count": int(results[column].isna().sum()),
            "total_rows": len(results),
            "missing_pct": (
                results[column].isna().mean() * 100
            ),
        })

    # Status distribution.
    status_counts = (
        results["status"]
        .fillna("MISSING_STATUS")
        .value_counts()
    )

    for status, count in status_counts.items():
        status_records.append({
            "season": season,
            "status": status,
            "record_count": int(count),
        })

    # Summary by round.
    for round_number, group in results.groupby("round"):

        round_summaries.append({
            "season": season,
            "round": int(round_number),
            "race_id": group["race_id"].iloc[0],
            "result_rows": len(group),
            "unique_drivers": group["driver_id"].nunique(),
            "duplicate_driver_rows": int(
                group.duplicated(
                    subset=["race_id", "driver_id"],
                    keep=False,
                ).sum()
            ),
        })

    season_summaries.append({
        "season": season,
        "scheduled_races": len(season_races),
        "races_with_results": len(result_race_ids),
        "missing_race_result_records": len(missing_race_ids),
        "unexpected_race_result_records": len(unexpected_race_ids),
        "result_rows": len(results),
        "unique_drivers": results["driver_id"].nunique(),
        "unique_constructors": results["constructor_id"].nunique(),
        "duplicate_race_driver_groups": int(
            results.loc[duplicate_mask]
            .groupby(["race_id", "driver_id"])
            .ngroups
        ),
    })

    print(f"\n{season}")
    print(f"  Scheduled races: {len(season_races)}")
    print(f"  Races with results: {len(result_race_ids)}")
    print(f"  Result rows: {len(results):,}")
    print(f"  Unique drivers: {results['driver_id'].nunique()}")
    print(f"  Duplicate race-driver rows: {len(duplicates)}")
    print(f"  Missing race IDs: {missing_race_ids}")
    print(f"  Unexpected race IDs: {unexpected_race_ids}")


season_summary_df = pd.DataFrame(season_summaries)
round_summary_df = pd.DataFrame(round_summaries)
missing_values_df = pd.DataFrame(missing_value_records)
status_df = pd.DataFrame(status_records)

if duplicate_records:
    duplicate_df = pd.concat(duplicate_records, ignore_index=True)
else:
    duplicate_df = pd.DataFrame()

save_report(season_summary_df, "historical_season_summary.csv")
save_report(round_summary_df, "historical_round_summary.csv")
save_report(missing_values_df, "historical_missing_values.csv")
save_report(status_df, "historical_status_distribution.csv")
save_report(duplicate_df, "historical_duplicate_results.csv")


# ============================================================
# 6. ACTUAL-START CLASSIFICATION
# ============================================================

print_section("ACTUAL-START CLASSIFICATION AUDIT")

start_summaries = []
start_details = []

for season, results in results_by_season.items():

    # Reuse the same classifier already used by the modern
    # and historical actual-start builder scripts.
    classified = results.copy()

    classified["is_actual_start"] = classified.apply(
        is_actual_start,
        axis=1,
    ).astype(int)

    classified["not_counted_as_start"] = (
        1 - classified["is_actual_start"]
    )

    start_summaries.append({
        "season": season,
        "entries": len(classified),
        "actual_starts": int(
            classified["is_actual_start"].sum()
        ),
        "not_counted_as_start": int(
            classified["not_counted_as_start"].sum()
        ),
        "unique_drivers": classified["driver_id"].nunique(),
    })

    # Keep the individual records for traceability.
    detail_columns = [
        column
        for column in [
            "season",
            "round",
            "race_id",
            "driver_id",
            "driver_name",
            "constructor_id",
            "constructor_name",
            "position_text",
            "laps",
            "status",
            "fastest_lap_time",
            "is_actual_start",
        ]
        if column in classified.columns
    ]

    start_details.append(classified[detail_columns])

    print(
        f"{season}: "
        f"{classified['is_actual_start'].sum():,} starts / "
        f"{len(classified):,} entries"
    )


start_summary_df = pd.DataFrame(start_summaries)
start_details_df = pd.concat(start_details, ignore_index=True)

save_report(
    start_summary_df,
    "historical_2012_2013_actual_start_summary.csv",
)

save_report(
    start_details_df,
    "historical_2012_2013_actual_start_details.csv",
)


# ============================================================
# 7. 2013 QUALIFYING / RESULT MISMATCH AUDIT
# ============================================================

print_section("2013 QUALIFYING AND RACE-RESULT MISMATCH AUDIT")

results_2013 = results_by_season[2013].copy()

require_columns(
    results_2013,
    ["race_id", "driver_id", "constructor_id"],
    "2013 race results",
)

# Check duplicates before merging. A many-to-many merge could
# otherwise create misleading mismatch records.
qualifying_duplicates = qualifying.duplicated(
    subset=["race_id", "driver_id"],
    keep=False,
)

result_duplicates = results_2013.duplicated(
    subset=["race_id", "driver_id"],
    keep=False,
)

if qualifying_duplicates.any():
    raise ValueError(
        "Duplicate 2013 qualifying race-driver records found. "
        "Resolve or investigate them before comparing datasets."
    )

if result_duplicates.any():
    raise ValueError(
        "Duplicate 2013 result race-driver records found. "
        "Resolve or investigate them before comparing datasets."
    )

qualifying_keys = qualifying[
    ["race_id", "driver_id"]
].drop_duplicates()

result_keys = results_2013[
    ["race_id", "driver_id"]
].drop_duplicates()

qualifying_comparison = qualifying_keys.merge(
    result_keys,
    on=["race_id", "driver_id"],
    how="outer",
    indicator=True,
)

# Add race and driver details to make the audit readable.
qualifying_comparison = qualifying_comparison.merge(
    qualifying[
        [
            "race_id",
            "driver_id",
            "round",
            "qualifying_position",
            "q1",
            "q2",
            "q3",
        ]
    ],
    on=["race_id", "driver_id"],
    how="left",
)

qualifying_comparison = qualifying_comparison.merge(
    results_2013[
        [
            "race_id",
            "driver_id",
            "constructor_id",
            "position_text",
            "laps",
            "status",
        ]
    ],
    on=["race_id", "driver_id"],
    how="left",
    suffixes=("_qualifying", "_result"),
)

qualifying_comparison["mismatch_type"] = (
    qualifying_comparison["_merge"].map({
        "left_only": "MISSING_RACE_RESULT",
        "right_only": "MISSING_QUALIFYING",
        "both": "MATCHED",
    })
)

qualifying_comparison = qualifying_comparison.drop(
    columns=["_merge"]
)

mismatches = qualifying_comparison[
    qualifying_comparison["mismatch_type"] != "MATCHED"
].copy()

print(f"2013 qualifying rows: {len(qualifying):,}")
print(f"2013 result rows: {len(results_2013):,}")
print(f"Matched driver-race pairs: {(qualifying_comparison['mismatch_type'] == 'MATCHED').sum():,}")
print(f"Missing qualifying: {(mismatches['mismatch_type'] == 'MISSING_QUALIFYING').sum()}")
print(f"Missing race result: {(mismatches['mismatch_type'] == 'MISSING_RACE_RESULT').sum()}")

save_report(
    qualifying_comparison,
    "historical_2013_qualifying_result_comparison.csv",
)

save_report(
    mismatches,
    "historical_2013_qualifying_mismatches.csv",
)


# ============================================================
# 8. CONSTRUCTOR LINEAGE COVERAGE
# ============================================================

print_section("CONSTRUCTOR LINEAGE COVERAGE AUDIT")

lineage_reports = []
lineage_merged_results = []

for season, results in results_by_season.items():

    # First join using the actual source constructor ID and season.
    merged = results.merge(
        lineage,
        on=["season", "constructor_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    merged["lineage_mapping_status"] = merged["_merge"].map({
        "both": "MAPPED",
        "left_only": "UNMAPPED",
    })

    unmapped = merged[
        merged["lineage_mapping_status"] == "UNMAPPED"
    ]

    lineage_reports.append({
        "season": season,
        "unique_source_constructors": results["constructor_id"].nunique(),
        "mapped_source_constructors": merged.loc[
            merged["_merge"] == "both",
            "constructor_id",
        ].nunique(),
        "unmapped_source_constructors": unmapped[
            "constructor_id"
        ].nunique(),
        "unmapped_result_rows": len(unmapped),
    })

    lineage_merged_results.append(merged.drop(columns=["_merge"]))

    print(f"\n{season}")
    print(f"  Source constructors: {results['constructor_id'].nunique()}")
    print(
        "  Mapped constructors: "
        f"{merged.loc[merged['lineage_mapping_status'] == 'MAPPED', 'constructor_id'].nunique()}"
    )
    print(f"  Unmapped result rows: {len(unmapped)}")

    if not unmapped.empty:
        print(
            unmapped[
                ["constructor_id", "constructor_name_kaggle"]
                if "constructor_name_kaggle" in unmapped.columns
                else ["constructor_id"]
            ].drop_duplicates().to_string(index=False)
        )


lineage_report_df = pd.DataFrame(lineage_reports)

all_lineage_results = pd.concat(
    lineage_merged_results,
    ignore_index=True,
)

save_report(
    lineage_report_df,
    "historical_constructor_lineage_coverage.csv",
)


# ============================================================
# 9. ENGINE RELATIONSHIP COVERAGE FOR 2013
# ============================================================

print_section("2013 ENGINE RELATIONSHIP COVERAGE")

lineage_2013 = lineage[
    lineage["season"] == 2013
].copy()

engine_2013 = engines[
    engines["season"] == 2013
].copy()

# Join engine data by season + canonical team ID.
# Do not compare constructor_id with canonical_team_id.
engine_coverage = lineage_2013.merge(
    engine_2013,
    on=["season", "canonical_team_id"],
    how="left",
    validate="many_to_one",
    indicator=True,
)

engine_coverage["engine_mapping_status"] = (
    engine_coverage["_merge"].map({
        "both": "MAPPED",
        "left_only": "UNMAPPED",
    })
)

engine_coverage = engine_coverage.drop(columns=["_merge"])

unknown_engine = engine_coverage[
    engine_coverage["engine_supplier"].isna()
    | engine_coverage["engine_relationship"].isna()
    | engine_coverage["works_team_flag"].isna()
].copy()

print(f"2013 lineage constructors: {len(lineage_2013)}")
print(f"2013 engine records: {len(engine_2013)}")
print(f"Unmapped/unknown 2013 engine records: {len(unknown_engine)}")

save_report(
    engine_coverage,
    "historical_2013_engine_coverage.csv",
)


# ============================================================
# 10. CONSTRUCTOR POINTS RECONCILIATION
# ============================================================

print_section("CONSTRUCTOR POINTS RECONCILIATION")

standings = load_constructor_standings()
if standings is None:
    raise ValueError(
        "load_constructor_standings() returned None. "
        "Check whether constructor_standings.csv exists."
    )

if standings.empty:
    raise ValueError(
        "constructor_standings.csv contains no records."
    )
# The raw standings file uses Ergast-style camelCase names.
# Accept either raw or normalized names, but fail if neither exists.
standings_rename = {
    "raceId": "race_id",
    "constructorId": "constructor_id",
}

standings = standings.rename(columns={
    old: new
    for old, new in standings_rename.items()
    if old in standings.columns
})

require_columns(
    standings,
    ["race_id", "constructor_id", "points"],
    "Constructor standings",
)

# Attach season and round to standings rows.
standings_with_races = standings.merge(
    races[["race_id", "season", "round"]],
    on="race_id",
    how="left",
    validate="many_to_one",
)

points_reconciliation = []

for season in SEASONS:

    season_results = results_by_season[season].copy()

    # Calculate points by original constructor ID first.
    # This prevents unmapped canonical identities from silently
    # disappearing from the points denominator.
    calculated = (
        season_results
        .groupby("constructor_id", as_index=False)["points"]
        .sum()
        .rename(columns={"points": "calculated_result_points"})
    )

    # Get the final constructor standings snapshot:
    # standings recorded at the final race round of the season.
    season_standings = standings_with_races[
        standings_with_races["season"] == season
    ].copy()

    if season_standings.empty:
        print(f"WARNING: No constructor standings found for {season}.")
        continue

    final_round = season_standings["round"].max()

    final_standings = season_standings[
        season_standings["round"] == final_round
    ].copy()

    # There should be one final standings row per constructor.
    if final_standings.duplicated(
        subset=["constructor_id"]
    ).any():
        raise ValueError(
            f"Duplicate final constructor standings in {season}."
        )

    final_standings = final_standings[
        ["constructor_id", "points"]
    ].rename(
        columns={"points": "official_standings_points"}
    )

    comparison = calculated.merge(
        final_standings,
        on="constructor_id",
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    comparison["season"] = season

    comparison["calculated_result_points"] = safe_numeric(
        comparison["calculated_result_points"]
    )

    comparison["official_standings_points"] = safe_numeric(
        comparison["official_standings_points"]
    )

    comparison["points_difference"] = (
        comparison["calculated_result_points"]
        - comparison["official_standings_points"]
    )

    # Attach canonical lineage only after checking the original
    # constructor IDs. An unmapped ID remains visible.
    # Drop `season` from season_lineage — comparison already has `season`,
    # so leaving it causes pandas to create season_x / season_y.
    season_lineage = lineage[
        lineage["season"] == season
    ][
        ["constructor_id", "canonical_team_id"]
    ]

    comparison = comparison.merge(
        season_lineage,
        on="constructor_id",
        how="left",
        validate="many_to_one",
    )

    comparison["reconciliation_status"] = comparison["_merge"].map({
        "both": "PRESENT_IN_BOTH",
        "left_only": "MISSING_FROM_STANDINGS",
        "right_only": "MISSING_FROM_RESULTS",
    })

    comparison = comparison.drop(columns=["_merge"])

    points_reconciliation.append(comparison)

    print(f"\n{season} final standings round: {final_round}")
    print(
        comparison[
            [
                "constructor_id",
                "canonical_team_id",
                "calculated_result_points",
                "official_standings_points",
                "points_difference",
                "reconciliation_status",
            ]
        ].to_string(index=False)
    )


if points_reconciliation:
    points_reconciliation_df = pd.concat(
        points_reconciliation,
        ignore_index=True,
    )

    save_report(
        points_reconciliation_df,
        "historical_constructor_points_reconciliation.csv",
    )
else:
    points_reconciliation_df = pd.DataFrame()


# ============================================================
# 11. DRIVER CONSTRUCTOR PARTICIPATION
# ============================================================

print_section("HISTORICAL DRIVER-CONSTRUCTOR PARTICIPATION")

participation = (
    all_lineage_results
    .groupby(
        [
            "season",
            "driver_id",
            "canonical_team_id",
        ],
        dropna=False,
        as_index=False,
    )
    .agg(
        race_entries=("race_id", "nunique"),
        source_constructor_ids=(
            "constructor_id",
            lambda values: ", ".join(
                sorted(set(values.dropna().astype(str)))
            ),
        ),
    )
)

# This describes constructors a driver appeared for during a
# season. It is NOT a verified pre-season roster assignment.
participation["interpretation"] = (
    "Observed race participation; not a pre-season roster"
)

save_report(
    participation,
    "historical_driver_constructor_participation.csv",
)

print(
    "\nNote: This report records actual race participation. "
    "It does not establish which constructor was announced "
    "before Round 1."
)


# ============================================================
# 12. FINAL AUDIT SUMMARY
# ============================================================

print_section("FINAL HISTORICAL AUDIT SUMMARY")

print("\nRace-result rows:")
for season in SEASONS:
    print(
        f"  {season}: "
        f"{len(results_by_season[season]):,}"
    )

print("\nDuplicate race-driver rows:")
print(f"  {len(duplicate_df):,}")

print("\nActual-start totals:")
print(start_summary_df.to_string(index=False))

print("\nUnmapped constructor lineage records:")
print(
    lineage_report_df[
        ["season", "unmapped_source_constructors", "unmapped_result_rows"]
    ].to_string(index=False)
)

print("\nUnknown 2013 engine records:")
print(len(unknown_engine))

if not points_reconciliation_df.empty:
    print("\nConstructor points differences:")
    print("\nDEBUG — points_reconciliation_df columns:")
    print(points_reconciliation_df.columns.tolist())
    print(
        points_reconciliation_df[
            [
                "season",
                "constructor_id",
                "points_difference",
                "reconciliation_status",
            ]
        ].to_string(index=False)
    )

print("\nAudit output directory:")
print(OUTPUT_DIR)

print_section("AUDIT SCRIPT COMPLETED")

print(
    "IMPORTANT: Completion means the audit reports were generated. "
    "It does not automatically mean every data-quality check passed. "
    "Review the reports and investigate all exceptions before "
    "using these historical seasons in feature engineering."
)
