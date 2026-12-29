
"""
build_metadata.py
=================

Builds two auditable metadata files:

1. constructor_lineage.csv
2. engine_relationships.csv

Constructor lineage:
    Historical constructor-season records discovered from Kaggle.
    Covers 2014–2026 only.

Engine relationships:
    Historical engine relationships for 2014–2026.
    Official 2027 forecast engine relationships are added separately.

Important:
    We do NOT create fictional 2027 historical constructor records.
    The 2027 engine roster is only used for forecasting.

Run from project root:
    python scripts/build_metadata.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config


# ============================================================
# 1. SETTINGS
# ============================================================

# Historical constructor lineage must include 2012 and 2013
# because these seasons support earlier-season feature calculations.
LINEAGE_START_SEASON = 2012
LINEAGE_END_SEASON = config.TRAIN_SEASONS[-1]

# Historical engine relationships also start in 2013.
# 2012 engine relationships are not currently required.
ENGINE_START_SEASON = 2013
ENGINE_END_SEASON = config.PREDICT_SEASON

# Forecast season for which we have a separately defined roster.
FORECAST_SEASON = config.PREDICT_SEASON


# ============================================================
# 2. RAW CONSTRUCTOR NAME -> STABLE TEAM LINEAGE
# ============================================================

LINEAGE_BY_NAME = {

    # Stable teams
    "ferrari": "ferrari",
    "mercedes": "mercedes",
    "red bull": "red_bull",
    "mclaren": "mclaren",
    "williams": "williams",

    # Renault / Lotus / Alpine
    "lotus f1": "renault",
    "renault": "renault",
    "alpine f1 team": "renault",
    "alpine": "renault",

    # Force India / Racing Point / Aston Martin
    "force india": "aston_martin",
    "racing point": "aston_martin",
    "aston martin": "aston_martin",

    # Sauber / Alfa Romeo / Audi
    "sauber": "sauber",
    "alfa romeo": "sauber",
    "audi": "sauber",

    # Toro Rosso / AlphaTauri / RB
    "toro rosso": "rb",
    "alphatauri": "rb",
    "rb f1 team": "rb",

    # Haas
    "haas f1 team": "haas",
    "haas": "haas",

    # Historic teams
    "marussia": "manor",
    "manor marussia": "manor",
    "caterham": "caterham",
    "hrt": "hrt",

    # New entrant
    "cadillac f1 team": "cadillac",
    "cadillac": "cadillac",
}


def normalize_raw_name(name: str) -> str:
    """Normalize whitespace and capitalization for lookup."""

    if not isinstance(name, str):
        return ""

    return " ".join(name.strip().lower().split())


def lineage_from_name(name: str) -> str:
    """Return stable team lineage, or empty string if unmapped."""

    return LINEAGE_BY_NAME.get(normalize_raw_name(name), "")


# ============================================================
# 3. HISTORICAL ENGINE RELATIONSHIP METADATA
# ============================================================

"""
Tuple format:

(
    canonical_team_id,
    start_season,
    end_season,
    engine_supplier,
    engine_relationship,
    works_team_flag,
    note
)

works_team_flag:

1 = Works team or formal works-level engine partnership.
0 = Customer team.

These historical mappings cover 2013–2026.
2012 engine relationships are currently not defined.
The 2027 forecast roster is defined separately below.
"""

ENGINE_RANGES = [

    # ========================================================
    # 2013 ENGINE RELATIONSHIPS — V8 ERA
    # ========================================================

    ("ferrari", 2013, 2013, "Ferrari",
     "works", 1, "2013 Ferrari works team"),

    ("mercedes", 2013, 2013, "Mercedes",
     "works", 1, "2013 Mercedes works team"),

    ("red_bull", 2013, 2013, "Renault",
     "works_partnership", 1, "2013 Red Bull-Renault partnership"),

    ("mclaren", 2013, 2013, "Mercedes",
     "customer", 0, "2013 McLaren-Mercedes"),

    ("renault", 2013, 2013, "Renault",
     "customer", 0, "2013 Lotus-Renault"),

    ("sauber", 2013, 2013, "Ferrari",
     "customer", 0, "2013 Sauber-Ferrari"),

    ("aston_martin", 2013, 2013, "Mercedes",
     "customer", 0, "2013 Force India-Mercedes"),

    ("williams", 2013, 2013, "Renault",
     "customer", 0, "2013 Williams-Renault"),

    ("rb", 2013, 2013, "Ferrari",
     "customer", 0, "2013 Toro Rosso-Ferrari"),

    ("caterham", 2013, 2013, "Renault",
     "customer", 0, "2013 Caterham-Renault"),

    ("manor", 2013, 2013, "Cosworth",
     "customer", 0, "2013 Marussia-Cosworth"),

    # Ferrari
    ("ferrari", 2014, 2026, "Ferrari",
     "works", 1, "Ferrari factory team"),

    # Mercedes
    ("mercedes", 2014, 2026, "Mercedes",
     "works", 1, "Mercedes factory team"),

    # Red Bull Racing
    ("red_bull", 2014, 2018, "Renault",
     "customer", 0, "Renault power unit"),

    ("red_bull", 2019, 2021, "Honda",
     "works_partnership", 1, "Honda works partnership"),

    ("red_bull", 2022, 2025,
     "Red Bull Powertrains (Honda support)",
     "works_partnership_rbpt", 1,
     "RBPT with Honda technical support"),

    ("red_bull", 2026, 2026, "Red Bull Ford",
     "works", 1, "Red Bull Ford power unit"),

    # McLaren
    ("mclaren", 2014, 2014, "Mercedes",
     "customer", 0, "Mercedes customer"),

    ("mclaren", 2015, 2017, "Honda",
     "works_partnership", 1, "Honda works partnership"),

    ("mclaren", 2018, 2020, "Renault",
     "customer", 0, "Renault customer"),

    ("mclaren", 2021, 2026, "Mercedes",
     "customer", 0, "Mercedes customer"),

    # Williams
    ("williams", 2014, 2026, "Mercedes",
     "customer", 0, "Mercedes customer"),

    # Renault / Lotus / Alpine lineage
    ("renault", 2014, 2014, "Renault",
     "customer", 0, "Lotus F1 Renault power unit"),

    ("renault", 2015, 2015, "Mercedes",
     "customer", 0, "Lotus F1 Mercedes power unit"),

    ("renault", 2016, 2025, "Renault",
     "works", 1, "Renault / Alpine factory power unit"),

    ("renault", 2026, 2026, "Mercedes",
     "customer", 0, "Alpine Mercedes customer"),

    # Force India / Racing Point / Aston Martin
    ("aston_martin", 2014, 2025, "Mercedes",
     "customer", 0, "Mercedes customer"),

    ("aston_martin", 2026, 2026, "Honda",
     "works_partnership", 1, "Aston Martin Honda works partnership"),

    # Sauber / Alfa Romeo / Audi
    ("sauber", 2014, 2025, "Ferrari",
     "customer", 0, "Ferrari customer"),

    ("sauber", 2026, 2026, "Audi",
     "works", 1, "Audi factory power unit"),

    # Toro Rosso / AlphaTauri / RB
    ("rb", 2014, 2015, "Renault",
     "customer", 0, "Toro Rosso Renault"),

    ("rb", 2016, 2017, "Ferrari",
     "customer", 0, "Toro Rosso Ferrari"),

    ("rb", 2018, 2019, "Honda",
     "customer", 0, "Toro Rosso / early Honda partnership"),

    ("rb", 2020, 2021, "Honda",
     "customer", 0, "AlphaTauri Honda"),

    ("rb", 2022, 2025,
     "Red Bull Powertrains (Honda support)",
     "customer", 0, "RBPT power unit"),

    ("rb", 2026, 2026, "Red Bull Ford",
     "customer", 0, "Red Bull Ford customer team"),

    # Haas
    ("haas", 2016, 2026, "Ferrari",
     "customer", 0, "Ferrari customer"),

    # Manor / Marussia
    ("manor", 2014, 2015, "Ferrari",
     "customer", 0, "Ferrari power unit"),

    ("manor", 2016, 2016, "Mercedes",
     "customer", 0, "Mercedes power unit"),

    # Caterham
    ("caterham", 2014, 2014, "Renault",
     "customer", 0, "Renault power unit"),

    # Cadillac
    ("cadillac", 2026, 2026, "Ferrari",
     "customer", 0, "Ferrari power unit"),
]


# ============================================================
# 4. 2027 FORECAST ENGINE ROSTER
# ============================================================

"""
These are forecast-season engine assignments.

They are intentionally separate from ENGINE_RANGES because
2027 is not a historical season in the training dataset.

The roster is based on the published 2027 FIA entry list.

Tuple format:

(
    engine_supplier,
    engine_relationship,
    works_team_flag,
    note
)
"""

FORECAST_ENGINE_ROSTER = {

    # Ferrari
    "ferrari": (
        "Ferrari",
        "works",
        1,
        "2027 FIA entry list: Ferrari power unit",
    ),

    # Mercedes
    "mercedes": (
        "Mercedes",
        "works",
        1,
        "2027 FIA entry list: Mercedes power unit",
    ),

    # Red Bull Racing
    "red_bull": (
        "Red Bull Ford",
        "works",
        1,
        "2027 FIA entry list: Red Bull Ford power unit",
    ),

    # McLaren
    "mclaren": (
        "Mercedes",
        "customer",
        0,
        "2027 FIA entry list: Mercedes customer",
    ),

    # Williams
    "williams": (
        "Mercedes",
        "customer",
        0,
        "2027 FIA entry list: Mercedes customer",
    ),

    # Alpine
    "renault": (
        "Mercedes",
        "customer",
        0,
        "2027 FIA entry list: Alpine Mercedes customer",
    ),

    # Aston Martin
    "aston_martin": (
        "Honda",
        "works_partnership",
        1,
        "2027 FIA entry list: Aston Martin Honda partnership",
    ),

    # Audi
    "sauber": (
        "Audi",
        "works",
        1,
        "2027 FIA entry list: Audi factory power unit",
    ),

    # Racing Bulls
    "rb": (
        "Red Bull Ford",
        "customer",
        0,
        "2027 FIA entry list: Red Bull Ford customer",
    ),

    # Haas
    "haas": (
        "Ferrari",
        "customer",
        0,
        "2027 FIA entry list: Ferrari customer",
    ),

    # Cadillac
    "cadillac": (
        "Ferrari",
        "customer",
        0,
        "2027 FIA entry list: Ferrari customer",
    ),
}


# ============================================================
# 5. ENGINE LOOKUP
# ============================================================

def lookup_engine(team_id: str, season: int) -> dict:
    """Find historical engine metadata for a team and season."""

    matches = [
        item for item in ENGINE_RANGES
        if item[0] == team_id
        and item[1] <= season <= item[2]
    ]

    if len(matches) > 1:
        raise ValueError(
            f"Overlapping historical engine mappings: "
            f"{team_id}, {season}"
        )

    if not matches:
        return {
            "engine_supplier": "unknown",
            "engine_relationship": "unknown",
            "works_team_flag": pd.NA,
            "confidence": "unverified",
            "note": "No historical engine mapping available",
        }

    (
        _,
        _,
        _,
        supplier,
        relationship,
        works_flag,
        note,
    ) = matches[0]

    return {
        "engine_supplier": supplier,
        "engine_relationship": relationship,
        "works_team_flag": works_flag,
        "confidence": "provisional",
        "note": note,
    }


def lookup_forecast_engine(team_id: str) -> dict:
    """Find the separately defined engine assignment for 2027."""

    if team_id not in FORECAST_ENGINE_ROSTER:
        return {
            "engine_supplier": "unknown",
            "engine_relationship": "unknown",
            "works_team_flag": pd.NA,
            "confidence": "unverified",
            "note": "Team missing from 2027 forecast roster",
        }

    supplier, relationship, works_flag, note = (
        FORECAST_ENGINE_ROSTER[team_id]
    )

    return {
        "engine_supplier": supplier,
        "engine_relationship": relationship,
        "works_team_flag": works_flag,
        "confidence": "official_entry_list",
        "note": note,
    }


# ============================================================
# 6. BUILD HISTORICAL CONSTRUCTOR LINEAGE
# ============================================================

def build_lineage() -> pd.DataFrame:
    """Discover actual constructor-season pairs from Kaggle."""

    results_path = config.KAGGLE_DIR / "results.csv"
    races_path = config.KAGGLE_DIR / "races.csv"
    constructors_path = config.KAGGLE_DIR / "constructors.csv"

    results = pd.read_csv(
        results_path,
        usecols=["raceId", "constructorId"],
    )

    races = pd.read_csv(
        races_path,
        usecols=["raceId", "year"],
    )

    constructors = pd.read_csv(
        constructors_path,
        usecols=["constructorId", "name"],
    )

    # Check key uniqueness before joining.
    if races["raceId"].duplicated().any():
        raise ValueError("Duplicate raceId values in races.csv")

    if constructors["constructorId"].duplicated().any():
        raise ValueError(
            "Duplicate constructorId values in constructors.csv"
        )

    merged = results.merge(
        races,
        on="raceId",
        how="left",
        validate="many_to_one",
        indicator="_race_merge",
    )

    if (merged["_race_merge"] != "both").any():
        raise ValueError("Some result rows have no matching race.")

    merged = merged.drop(columns="_race_merge")

    merged = merged.merge(
        constructors,
        on="constructorId",
        how="left",
        validate="many_to_one",
        indicator="_constructor_merge",
    )

    if (merged["_constructor_merge"] != "both").any():
        raise ValueError(
            "Some result rows have no matching constructor."
        )

    merged = merged.drop(columns="_constructor_merge")

    # Historical lineage only: never include the 2027 forecast roster.
    merged = merged[
        merged["year"].between(
            LINEAGE_START_SEASON,
            LINEAGE_END_SEASON,
        )
    ].copy()

    merged = merged.rename(
        columns={
            "year": "season",
            "constructorId": "constructor_id",
            "name": "constructor_name_kaggle",
        }
    )

    pairs = (
        merged[
            ["season", "constructor_id", "constructor_name_kaggle"]
        ]
        .drop_duplicates()
        .sort_values(["season", "constructor_id"])
        .reset_index(drop=True)
    )

    pairs["season"] = pairs["season"].astype(int)

    pairs["name_normalized"] = pairs[
        "constructor_name_kaggle"
    ].apply(config.canonical_team_name)

    pairs["canonical_team_id"] = pairs[
        "constructor_name_kaggle"
    ].apply(lineage_from_name)

    pairs["lineage_note"] = pairs.apply(
        lambda row: (
            f"Mapped to lineage {row['canonical_team_id']}"
            if row["canonical_team_id"]
            else "UNMAPPED_NAME"
        ),
        axis=1,
    )

    return pairs


# ============================================================
# 7. BUILD HISTORICAL + 2027 ENGINE RELATIONSHIPS
# ============================================================

def build_engine_relationships(
    lineage: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create historical engine rows from lineage, then append
    the separate 2027 forecast roster.
    """

    historical_pairs = (
        lineage[
            ["season", "canonical_team_id"]
        ]
        .drop_duplicates()
        .sort_values(
            ["season", "canonical_team_id"]
        )
        .reset_index(drop=True)
    )

    rows = []

    # --------------------------------------------------------
    # A. Historical engine relationships: 2014–2026
    # --------------------------------------------------------

    for row in historical_pairs.itertuples(index=False):

        mapping = lookup_engine(
            row.canonical_team_id,
            int(row.season),
        )

        rows.append({
            "season": int(row.season),
            "canonical_team_id": row.canonical_team_id,
            **mapping,
        })

    # --------------------------------------------------------
    # B. Forecast engine relationships: 2027
    # --------------------------------------------------------

    for team_id in sorted(FORECAST_ENGINE_ROSTER):

        mapping = lookup_forecast_engine(team_id)

        rows.append({
            "season": FORECAST_SEASON,
            "canonical_team_id": team_id,
            **mapping,
        })

    engines = pd.DataFrame(rows)

    return engines.sort_values(
        ["season", "canonical_team_id"]
    ).reset_index(drop=True)


# ============================================================
# 8. VALIDATION
# ============================================================

def validate_metadata(
    lineage: pd.DataFrame,
    engines: pd.DataFrame,
) -> bool:
    """Validate metadata before allowing files to be written."""

    print("\n" + "=" * 65)
    print("METADATA VALIDATION")
    print("=" * 65)

    errors = []

    # --------------------------------------------------------
    # A. Historical lineage validation
    # --------------------------------------------------------

    duplicate_lineage = lineage.duplicated(
        ["season", "constructor_id"]
    ).sum()

    print(f"Duplicate lineage records: {duplicate_lineage}")

    if duplicate_lineage:
        errors.append("Duplicate lineage records")

    unmapped = lineage[
        lineage["canonical_team_id"].eq("")
    ]

    print(f"Unmapped constructor names: {len(unmapped)}")

    if not unmapped.empty:
        print(
            unmapped[
                ["season", "constructor_id", "constructor_name_kaggle"]
            ].to_string(index=False)
        )
        errors.append("Unmapped constructor names")

    empty_ids = lineage["canonical_team_id"].isna().sum()

    if empty_ids:
        errors.append("Missing canonical team IDs")

    # --------------------------------------------------------
    # B. Engine duplicate validation
    # --------------------------------------------------------

    duplicate_engine = engines.duplicated(
        ["season", "canonical_team_id"]
    ).sum()

    print(f"Duplicate engine records: {duplicate_engine}")

    if duplicate_engine:
        errors.append("Duplicate engine records")

    # --------------------------------------------------------
    # C. Expected engine keys
    # --------------------------------------------------------

    # Historical engine keys must match historical lineage keys.
    historical_keys = set(
        zip(lineage["season"], lineage["canonical_team_id"])
    )

    # 2027 engine keys must match the explicit forecast roster.
    forecast_keys = {
        (FORECAST_SEASON, team_id)
        for team_id in FORECAST_ENGINE_ROSTER
    }

    expected_engine_keys = historical_keys | forecast_keys

    actual_engine_keys = set(
        zip(engines["season"], engines["canonical_team_id"])
    )

    missing_engine = expected_engine_keys - actual_engine_keys
    unexpected_engine = actual_engine_keys - expected_engine_keys

    print(f"Missing expected engine records: {len(missing_engine)}")
    print(f"Unexpected engine records: {len(unexpected_engine)}")

    if missing_engine:
        errors.append("Missing expected engine records")

    if unexpected_engine:
        errors.append("Unexpected engine records")

    # --------------------------------------------------------
    # D. Unknown engine relationships
    # --------------------------------------------------------

    unknown = engines[
        engines["engine_relationship"].eq("unknown")
    ]

    print(f"Unknown engine relationships: {len(unknown)}")

    if not unknown.empty:
        print(
            unknown[
                ["season", "canonical_team_id"]
            ].to_string(index=False)
        )

    # Historical unknowns are warnings.
    # 2027 unknowns are errors because the forecast roster
    # should explicitly define every 2027 team.
    unknown_forecast = unknown[
        unknown["season"] == FORECAST_SEASON
    ]

    if not unknown_forecast.empty:
        errors.append("Unknown 2027 forecast engine assignments")

    # --------------------------------------------------------
    # E. Validate forecast roster completeness
    # --------------------------------------------------------

    forecast_rows = engines[
        engines["season"] == FORECAST_SEASON
    ]

    print(
        f"2027 forecast teams: {len(forecast_rows)}"
    )

    if len(forecast_rows) != len(FORECAST_ENGINE_ROSTER):
        errors.append("Incorrect number of 2027 forecast teams")

    # --------------------------------------------------------
    # F. Season coverage
    # --------------------------------------------------------

    print("\nSeason coverage:")

    for season in range(
        ENGINE_START_SEASON,
        ENGINE_END_SEASON + 1,
    ):

        lineage_count = int(
            (lineage["season"] == season).sum()
        )

        engine_count = int(
            (engines["season"] == season).sum()
        )

        if season <= LINEAGE_END_SEASON:

            print(
                f"{season}: "
                f"{lineage_count} historical constructor rows / "
                f"{engine_count} engine rows"
            )

            if lineage_count == 0:
                errors.append(
                    f"No historical lineage records for {season}"
                )

        else:

            print(
                f"{season}: "
                f"{lineage_count} historical constructor rows / "
                f"{engine_count} forecast engine rows"
            )

            if lineage_count != 0:
                errors.append(
                    "2027 should not contain historical lineage rows"
                )

            if engine_count != len(FORECAST_ENGINE_ROSTER):
                errors.append(
                    "2027 forecast engine row count is incorrect"
                )

    # --------------------------------------------------------
    # G. Final result
    # --------------------------------------------------------

    print("\n" + "-" * 65)

    if errors:

        print("VALIDATION FAILED")

        for error in errors:
            print(f" - {error}")

        return False

    print("VALIDATION PASSED")
    print(
        "Historical lineage remains separate from the 2027 forecast roster."
    )
    print(
        "Unknown historical engine mappings, if any, remain explicitly unknown."
    )

    return True


# ============================================================
# 9. MAIN
# ============================================================

def main() -> None:

    print("Building historical constructor lineage metadata...")

    lineage = build_lineage()

    print(
        f"Historical constructor-season records: {len(lineage)}"
    )

    print("\nBuilding historical + 2027 engine metadata...")

    engines = build_engine_relationships(lineage)

    print(
        f"Total engine relationship records: {len(engines)}"
    )

    # Validate BEFORE writing files.
    if not validate_metadata(lineage, engines):

        print("\nNo metadata files were written.")
        sys.exit(1)

    output_dir = config.METADATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    lineage_path = output_dir / "constructor_lineage.csv"
    engine_path = output_dir / "engine_relationships.csv"

    lineage.to_csv(lineage_path, index=False)
    engines.to_csv(engine_path, index=False)

    print("\n" + "=" * 65)
    print("METADATA FILES CREATED")
    print("=" * 65)

    print(f"Lineage: {lineage_path}")
    print(f"Engines: {engine_path}")

    print("\nNext: inspect both CSV files and verify the 2027 rows.")


if __name__ == "__main__":
    main()
