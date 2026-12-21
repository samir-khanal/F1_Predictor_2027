
"""Run basic checks on the central F1 data loader."""

import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    load_core_data,
    validate_results,
    season_completeness_report,
)


def main():
    print("Loading core F1 datasets...")

    data = load_core_data()

    results = data["results"]
    qualifying = data["qualifying"]

    print("\n========== DATASET SHAPES ==========")

    for name, df in data.items():
        print(f"{name:15s}: {df.shape}")

    print("\n========== RESULTS VALIDATION ==========")

    validate_results(
        results,
        season_start=2014,
        season_end=2026,
    )

    print("\n========== SEASON COMPLETENESS ==========")

    completeness = season_completeness_report(
        results,
        qualifying,
    )

    print(completeness.to_string(index=False))

    print("\n========== SAMPLE RESULT ROWS ==========")

    sample_columns = [
        "season",
        "round",
        "race_name",
        "driver_id",
        "driver_code",
        "constructor_name",
        "grid_position",
        "position_order",
        "points",
        "status",
    ]

    print(
        results[sample_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nData loader test completed.")


if __name__ == "__main__":
    main()
