"""
config.py
=========
Central configuration for the F1 Championship Monte Carlo project.

Why this file exists
--------------------
F1 data has hard structural breaks (2014 hybrid era, 2018 FastF1 telemetry,
2021 ATR sliding scale, 2022 ground-effect regs, 2026 overhaul). If those
boundaries live only in notebooks, they WILL drift and cause leakage.
Every other module imports from here. Change a decision in ONE place.

Target:
    Predict the 2027 Formula 1 Drivers' and Constructors' Championships.

Training seasons:
    2014-2026

Backtest:
    2025, using only information available before the 2025 season began.

Important:
    - No post-season information may leak into pre-season features.
    - Constructor identity and team lineage are separate concepts.
    - Historical engine relationships belong in metadata CSV files.
    - ATR data did not exist before 2021.
"""

from pathlib import Path
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

KAGGLE_DIR = RAW_DIR / "kaggle"
JOLPICA_DIR = RAW_DIR / "jolpica"
FASTF1_DIR = RAW_DIR / "fastf1"
METADATA_DIR = RAW_DIR / "metadata"

PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

FEATURES_CSV = PROCESSED_DIR / "season_driver_features.csv"
CONSTRUCTOR_FEATURES_CSV = (
    PROCESSED_DIR / "season_constructor_features.csv"
)

POINTS_MODEL_PATH = MODELS_DIR / "points_model.joblib"
DNF_MODEL_PATH = MODELS_DIR / "dnf_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

CONSTRUCTOR_LINEAGE_CSV = (
    METADATA_DIR / "constructor_lineage.csv"
)

ENGINE_RELATIONSHIPS_CSV = (
    METADATA_DIR / "engine_relationships.csv"
)


# ============================================================
# 2. PROJECT SETTINGS
# ============================================================

FIRST_TRAINING_SEASON = 2014
LAST_TRAINING_SEASON = 2026

TRAIN_SEASONS = list(
    range(FIRST_TRAINING_SEASON, LAST_TRAINING_SEASON + 1)
)

PREDICT_SEASON = 2027
BACKTEST_YEAR = 2025

SEED = 42
N_SIMULATIONS = 10_000

MIN_DRIVER_STARTS = 5

assert PREDICT_SEASON > LAST_TRAINING_SEASON
assert BACKTEST_YEAR in TRAIN_SEASONS


# ============================================================
# 3. REGULATION PERIODS
# ============================================================

HYBRID_ERA_START = 2014
FASTF1_DATA_START = 2018
ATR_SCALE_START = 2021
GROUND_EFFECT_START = 2022
NEXT_OVERHAUL_YEAR = 2026

REGULATION_OVERHAUL_YEARS = {
    2014,
    2017,
    2022,
    2026,
}


def reg_cycle_year(season: int) -> int:
    """
    Return the broad regulation-cycle year.

    1 = first year of a major regulation cycle
    2 = second year
    3 = third year or later
    """

    if season < FIRST_TRAINING_SEASON:
        raise ValueError(
            f"Season {season} is before the project's "
            f"starting season {FIRST_TRAINING_SEASON}."
        )

    previous_overhauls = [
        year
        for year in REGULATION_OVERHAUL_YEARS
        if year <= season
    ]

    if not previous_overhauls:
        raise ValueError(
            f"No regulation cycle defined for {season}."
        )

    latest_overhaul = max(previous_overhauls)

    return min(season - latest_overhaul + 1, 3)


# ============================================================
# 4. WINTER REGULATION CHANGE SCORE
# ============================================================
# Project-defined heuristic, NOT an official FIA rating.
#
# 0 = little/no major change
# 1 = relatively small change
# 2 = substantial change
# 3 = major regulation transition
#
# The values must be treated as modelling assumptions and
# evaluated using temporal backtesting.

WINTER_RULE_CHANGE_SCORE = {
    2014: 3,
    2015: 1,
    2016: 1,
    2017: 2,
    2018: 1,
    2019: 1,
    2020: 0,
    2021: 1,
    2022: 3,
    2023: 1,
    2024: 1,
    2025: 0,
    2026: 3,
    2027: 2,
}


# ============================================================
# 5. AERODYNAMIC TESTING RESTRICTIONS (ATR)
# ============================================================
# ATR was introduced in 2021.
# Therefore, pre-2021 allocation values must be NaN,
# not an invented 100%.

ATR_2021_SCALE = {
    1: 90.0,
    2: 92.5,
    3: 95.0,
    4: 97.5,
    5: 100.0,
    6: 102.5,
    7: 105.0,
    8: 107.5,
    9: 110.0,
    10: 112.5,
}

ATR_2022_PLUS_SCALE = {
    1: 70.0,
    2: 75.0,
    3: 80.0,
    4: 85.0,
    5: 90.0,
    6: 95.0,
    7: 100.0,
    8: 105.0,
    9: 110.0,
    10: 115.0,
    11: 115.0,
}


def atr_allocation_percentage(
    season: int,
    previous_constructor_position: int | None,
) -> float | None:
    """
    Return an estimated ATR allocation percentage.

    The previous-season constructor position is used.

    Returns None:
        - Before ATR existed.
        - If the previous position is unavailable.
        - If the position is not represented in the table.

    Important:
        For actual model training, use the ATR allocation
        that was known at the relevant prediction date.
        The annual position lookup is only a fallback estimate.
    """

    if season < ATR_SCALE_START:
        return None

    if previous_constructor_position is None:
        return None

    try:
        position = int(previous_constructor_position)
    except (TypeError, ValueError):
        return None

    if season == 2021:
        return ATR_2021_SCALE.get(position)

    return ATR_2022_PLUS_SCALE.get(position)


# ============================================================
# 6. POWER-UNIT REGULATION CHANGES
# ============================================================
# 1 = material power-unit technical regulation change
# 0 = no material change recorded for this feature.
#
# 2027 remains 1 because the 2027 PU framework includes
# material amendments to the 2026 framework.
#
# This is separate from WINTER_RULE_CHANGE_SCORE.

POWER_UNIT_REGULATION_CHANGE = {
    2014: 1,
    2015: 0,
    2016: 0,
    2017: 0,
    2018: 0,
    2019: 0,
    2020: 0,
    2021: 0,
    2022: 0,
    2023: 0,
    2024: 0,
    2025: 0,
    2026: 1,
    2027: 1,
}


# ============================================================
# 7. CONSTRUCTOR NAME NORMALIZATION
# ============================================================
# These are constructor-name keys, NOT team lineage keys.
#
# Example:
#   Force India -> force_india
#   Racing Point -> racing_point
#   Aston Martin -> aston_martin
#
# Their shared lineage will be represented separately in
# constructor_lineage.csv.

CONSTRUCTOR_NAME_ALIASES = {
    "ferrari": "ferrari",

    "mercedes": "mercedes",
    "mercedes-amg": "mercedes",
    "mercedes amg petronas f1 team": "mercedes",

    "red bull": "red_bull",
    "red bull racing": "red_bull",

    "mclaren": "mclaren",
    "mclaren-honda": "mclaren",
    "mclaren renault": "mclaren",
    "mclaren-mercedes": "mclaren",

    "williams": "williams",
    "williams racing": "williams",

    "renault": "renault",
    "lotus f1": "lotus",
    "lotus f1 team": "lotus",

    "alpine": "alpine",
    "alpine f1 team": "alpine",

    "force india": "force_india",
    "force india mercedes": "force_india",
    "racing point": "racing_point",
    "aston martin": "aston_martin",
    "aston martin racing": "aston_martin",

    "sauber": "sauber",
    "alfa romeo": "alfa_romeo",
    "alfa romeo racing": "alfa_romeo",
    "stake": "sauber",
    "kick sauber": "sauber",
    "stake f1 team kick sauber": "sauber",

    "toro rosso": "toro_rosso",
    "scuderia toro rosso": "toro_rosso",
    "alphatauri": "alphatauri",
    "scuderia alphatauri": "alphatauri",
    "rb": "rb",
    "rb f1 team": "rb",
    "racing bulls": "racing_bulls",

    "haas": "haas",
    "haas f1 team": "haas",

    "audi": "audi",
    "cadillac": "cadillac",
    "cadillac f1 team": "cadillac",

    "caterham": "caterham",
    "marussia": "marussia",
    "manor": "manor",
    "manor marussia": "manor",
}


def canonical_team_name(raw_name: str) -> str:
    """
    Normalize a raw constructor name.

    This function does not determine historical team lineage.
    """

    if pd.isna(raw_name):
        return ""

    key = " ".join(
        str(raw_name).strip().lower().split()
    )

    if not key:
        return ""

    if key in CONSTRUCTOR_NAME_ALIASES:
        return CONSTRUCTOR_NAME_ALIASES[key]

    return key.replace(" ", "_").replace("-", "_")


# ============================================================
# 8. HISTORICAL RACE POINTS RULES
# ============================================================

POINTS_SYSTEM = {
    1: 25,
    2: 18,
    3: 15,
    4: 12,
    5: 10,
    6: 8,
    7: 6,
    8: 4,
    9: 2,
    10: 1,
}

FASTEST_LAP_POINT = 1

FASTEST_LAP_POINT_SEASONS = set(
    range(2019, 2025)
)

# The 2014 Abu Dhabi Grand Prix was worth double points.
DOUBLE_POINTS_FINAL_ROUND = {
    2014: 19,
}

SPRINT_POINTS_2021 = {
    1: 3,
    2: 2,
    3: 1,
}

SPRINT_POINTS_2022_PLUS = {
    1: 8,
    2: 7,
    3: 6,
    4: 5,
    5: 4,
    6: 3,
    7: 2,
    8: 1,
}


def get_sprint_points_system(season: int) -> dict[int, int]:
    """Return the sprint points system for a season."""

    if season == 2021:
        return SPRINT_POINTS_2021.copy()

    if season >= 2022:
        return SPRINT_POINTS_2022_PLUS.copy()

    return {}


def fastest_lap_bonus_available(season: int) -> bool:
    """Whether the historical fastest-lap bonus existed."""

    return season in FASTEST_LAP_POINT_SEASONS


def get_race_points(
    finishing_position: int | None,
    season: int,
    round_number: int,
    fastest_lap_rank: int | None = None,
) -> float:
    """
    Calculate historical Grand Prix points.

    Sprint points are handled separately.
    """

    if finishing_position is None or pd.isna(finishing_position):
        return 0.0

    position = int(finishing_position)
    points = float(POINTS_SYSTEM.get(position, 0))

    if (
        season in DOUBLE_POINTS_FINAL_ROUND
        and round_number == DOUBLE_POINTS_FINAL_ROUND[season]
    ):
        points *= 2

    if (
        fastest_lap_bonus_available(season)
        and fastest_lap_rank is not None
        and not pd.isna(fastest_lap_rank)
        and int(fastest_lap_rank) == 1
        and 1 <= position <= 10
    ):
        points += FASTEST_LAP_POINT

    return points


# ============================================================
# 9. DNF CLASSIFICATION TOKENS
# ============================================================

DNF_STATUS_TOKENS = {
    "accident",
    "collision",
    "engine",
    "gearbox",
    "hydraulics",
    "electrical",
    "suspension",
    "brakes",
    "clutch",
    "overheating",
    "mechanical",
    "spun off",
    "retired",
    "undertray",
    "water leak",
    "fuel pressure",
    "oil leak",
    "wheel",
    "driveshaft",
    "power unit",
    "exhaust",
    "fuel pump",
    "tyre",
    "vibrations",
    "cooling system",
}

# Do not automatically classify DSQ, DNS, DNQ or NC as
# ordinary race DNFs. These need separate handling.


# ============================================================
# 10. FEATURE SCHEMA
# ============================================================

IDENTIFIER_COLS = [
    "season",
    "driver_id",
    "driver_code",
    "constructor_id",
]

REGULATION_COLS = [
    "reg_cycle_year",
    "winter_rule_change_score",
    "prev_atr_allocation_pct",
    "atr_change_from_previous",
    "is_works_team",
    "engine_supplier",
    "engine_relationship",
    "engine_change",
    "power_unit_regulation_change",
]

MOMENTUM_COLS = [
    "prev_last5_points_share",
    "prev_last5_quali_gap_pct",
    "prev_development_slope",
    "prev_yoy_constructor_jump",
]

TEAM_BASELINE_COLS = [
    "prev_season_constructor_rank",
    "prev_season_dnf_rate",
    "prev_podium_or_win_conversion",
]

DRIVER_DYNAMICS_COLS = [
    "teammate_quali_delta_pct",
    "teammate_points_share_ratio",
    "prev_race_vs_quali_delta",
    "is_new_team",
    "driver_f1_experience_years",
    "is_rookie",
]

TESTING_COLS = [
    "test_total_laps_pct",
    "test_long_run_pace_delta",
]

TESTING_INDICATOR_COLS = [
    "has_testing_data",
]

MISSING_INDICATOR_COLS = [
    "has_atr_data",
]

TARGET_COLS = [
    "target_points_per_race",
    "target_dnf_prob",
]

ALL_FEATURE_COLS = (
    REGULATION_COLS
    + MOMENTUM_COLS
    + TEAM_BASELINE_COLS
    + DRIVER_DYNAMICS_COLS
    + TESTING_COLS
    + TESTING_INDICATOR_COLS
    + MISSING_INDICATOR_COLS
)

ALL_COLS = (
    IDENTIFIER_COLS
    + ALL_FEATURE_COLS
    + TARGET_COLS
)


# ============================================================
# 11. STRUCTURAL MISSINGNESS
# ============================================================

# Values are the first season in which the feature could exist.
# Earlier seasons should be NaN, not zero or an invented value.

STRUCTURAL_MISSING = {
    "prev_atr_allocation_pct": ATR_SCALE_START,
    "atr_change_from_previous": ATR_SCALE_START,
    "test_total_laps_pct": FASTF1_DATA_START,
    "test_long_run_pace_delta": FASTF1_DATA_START,
}

ACCIDENTAL_MISSING_STRATEGY = "median_plus_indicator"


# ============================================================
# 12. SCHEMA VALIDATION
# ============================================================

# Expected number of columns in the complete dataset.
# This includes identifiers + features + targets.
EXPECTED_TOTAL_COLUMN_COUNT = 32

# Expected number of actual machine-learning input features.
# Identifiers and target columns are excluded.
EXPECTED_FEATURE_COUNT = 26


# Check total dataset columns.
assert len(ALL_COLS) == EXPECTED_TOTAL_COLUMN_COUNT, (
    f"Expected {EXPECTED_TOTAL_COLUMN_COUNT} total columns, "
    f"but found {len(ALL_COLS)}."
)

# Check actual ML feature columns.
assert len(ALL_FEATURE_COLS) == EXPECTED_FEATURE_COUNT, (
    f"Expected {EXPECTED_FEATURE_COUNT} feature columns, "
    f"but found {len(ALL_FEATURE_COLS)}."
)

# Check target columns.
assert len(TARGET_COLS) == 2, (
    f"Expected 2 target columns, "
    f"but found {len(TARGET_COLS)}."
)

# Check that all column names are unique.
assert len(ALL_COLS) == len(set(ALL_COLS)), (
    "Duplicate column names found in ALL_COLS."
)

# Check that targets are not included in model features.
assert set(ALL_FEATURE_COLS).isdisjoint(TARGET_COLS), (
    "Target columns must not appear in the feature list."
)

# Check that identifiers are not included in model features.
assert set(IDENTIFIER_COLS).isdisjoint(ALL_FEATURE_COLS), (
    "Identifier columns must not appear in the feature list."
)

# Check that all three groups together form the complete schema.
assert (
    set(IDENTIFIER_COLS)
    | set(ALL_FEATURE_COLS)
    | set(TARGET_COLS)
) == set(ALL_COLS), (
    "The complete schema does not match its identifier, "
    "feature, and target columns."
)

assert set(TRAIN_SEASONS) == set(range(2014, 2027))

assert 2027 in WINTER_RULE_CHANGE_SCORE
assert 2027 in POWER_UNIT_REGULATION_CHANGE


# ============================================================
# 13. CREATE PROJECT DIRECTORIES
# ============================================================

for directory in [
    KAGGLE_DIR,
    JOLPICA_DIR,
    FASTF1_DIR,
    METADATA_DIR,
    PROCESSED_DIR,
    MODELS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 14. SELF-TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("F1 CHAMPIONSHIP MONTE CARLO CONFIGURATION")
    print("=" * 55)

    print(f"Training seasons : {TRAIN_SEASONS[0]}-{TRAIN_SEASONS[-1]}")
    print(f"Prediction season: {PREDICT_SEASON}")
    print(f"Backtest season  : {BACKTEST_YEAR}")
    print(f"Simulation runs  : {N_SIMULATIONS}")
    print(f"Random seed      : {SEED}")

    print(f"Total columns    : {len(ALL_COLS)}")
    print(f"Feature columns  : {len(ALL_FEATURE_COLS)}")
    print(f"Target columns   : {len(TARGET_COLS)}")

    print(f"2027 winter score: {WINTER_RULE_CHANGE_SCORE[2027]}")
    print(
        "2027 PU change  : "
        f"{POWER_UNIT_REGULATION_CHANGE[2027]}"
    )

    print(f"2014 cycle year  : {reg_cycle_year(2014)}")
    print(f"2027 cycle year  : {reg_cycle_year(2027)}")

    print(
        "ATR before 2021 : "
        f"{atr_allocation_percentage(2020, 1)}"
    )

    print(
        "ATR 2021 P1     : "
        f"{atr_allocation_percentage(2021, 1)}"
    )

    print(
        "ATR 2022 P1     : "
        f"{atr_allocation_percentage(2022, 1)}"
    )

    print(
        "Normalized name : "
        f"{canonical_team_name('Alfa Romeo')}"
    )

    print("=" * 55)
    print("CONFIGURATION CHECK PASSED")
