
"""
build_metadata.py
=================

Builds two auditable metadata files:

1. constructor_lineage.csv
2. engine_relationships.csv

The constructor inventory is discovered from the actual Kaggle files.
No constructor IDs are hardcoded.

Run:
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

START_SEASON = 2014
END_SEASON = 2026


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
# 3. ENGINE RELATIONSHIP METADATA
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

works_team_flag definition:

1 = Works team or formal works-level engine partnership.
0 = Customer team.

This is a project feature definition, not a claim that every
works partnership means the engine manufacturer owns the team.
"""

ENGINE_RANGES = [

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
    # 2014: Lotus F1 used Renault power units.
    ("renault", 2014, 2014, "Renault",
    "customer", 0, "Lotus F1 Renault power unit"),

    # 2015: Lotus F1 switched to Mercedes power units.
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


def lookup_engine(team_id: str, season: int) -> dict:
    """Find the engine relationship for a team and season."""

    matches = [
        item for item in ENGINE_RANGES
        if item[0] == team_id
        and item[1] <= season <= item[2]
    ]

    if len(matches) > 1:
        raise ValueError(
            f"Overlapping engine mappings: {team_id}, {season}"
        )

    if not matches:
        return {
            "engine_supplier": "unknown",
            "engine_relationship": "unknown",
            "works_team_flag": pd.NA,
            "confidence": "unverified",
            "note": "No engine mapping available",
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


# ============================================================
# 4. BUILD CONSTRUCTOR LINEAGE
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

    merged = merged[
        merged["year"].between(START_SEASON, END_SEASON)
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
# 5. BUILD ENGINE RELATIONSHIPS
# ============================================================

def build_engine_relationships(
    lineage: pd.DataFrame,
) -> pd.DataFrame:
    """Create one engine row per season and canonical team."""

    pairs = (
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

    for row in pairs.itertuples(index=False):

        mapping = lookup_engine(
            row.canonical_team_id,
            int(row.season),
        )

        rows.append({
            "season": int(row.season),
            "canonical_team_id": row.canonical_team_id,
            **mapping,
        })

    return pd.DataFrame(rows)


# ============================================================
# 6. VALIDATION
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

    # Check duplicate lineage records.
    duplicate_lineage = lineage.duplicated(
        ["season", "constructor_id"]
    ).sum()

    print(f"Duplicate lineage records: {duplicate_lineage}")

    if duplicate_lineage:
        errors.append("Duplicate lineage records")

    # Check duplicate engine records.
    duplicate_engine = engines.duplicated(
        ["season", "canonical_team_id"]
    ).sum()

    print(f"Duplicate engine records: {duplicate_engine}")

    if duplicate_engine:
        errors.append("Duplicate engine records")

    # Check unmapped constructor names.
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

    # Check empty canonical IDs.
    empty_ids = lineage["canonical_team_id"].isna().sum()

    if empty_ids:
        errors.append("Missing canonical team IDs")

    # Check engine key coverage.
    lineage_keys = set(
        zip(lineage["season"], lineage["canonical_team_id"])
    )

    engine_keys = set(
        zip(engines["season"], engines["canonical_team_id"])
    )

    missing_engine = lineage_keys - engine_keys
    orphan_engine = engine_keys - lineage_keys

    print(f"Missing engine mappings: {len(missing_engine)}")
    print(f"Orphan engine mappings: {len(orphan_engine)}")

    if missing_engine:
        errors.append("Missing engine mapping rows")

    if orphan_engine:
        errors.append("Orphan engine mapping rows")

    # Unknown engine relationships are warnings, not fabricated zeros.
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

    # Season coverage.
    print("\nSeason coverage:")

    for season in range(START_SEASON, END_SEASON + 1):

        l_count = int(
            (lineage["season"] == season).sum()
        )

        e_count = int(
            (engines["season"] == season).sum()
        )

        print(
            f"{season}: "
            f"{l_count} constructor rows / "
            f"{e_count} engine rows"
        )

        if l_count == 0:
            errors.append(f"No lineage records for {season}")

        if e_count == 0:
            errors.append(f"No engine records for {season}")

    print("\n" + "-" * 65)

    if errors:
        print("VALIDATION FAILED")

        for error in errors:
            print(f" - {error}")

        return False

    print("VALIDATION PASSED")
    print(
        "Unknown engine mappings, if any, remain explicitly unknown."
    )

    return True


# ============================================================
# 7. MAIN
# ============================================================

def main() -> None:

    print("Building constructor lineage metadata...")

    lineage = build_lineage()

    print(f"Constructor-season records: {len(lineage)}")

    print("\nBuilding engine relationship metadata...")

    engines = build_engine_relationships(lineage)

    print(f"Engine relationship records: {len(engines)}")

    # Validate BEFORE writing.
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

    print("\nNext: inspect both CSV files and review provisional mappings.")


if __name__ == "__main__":
    main()
