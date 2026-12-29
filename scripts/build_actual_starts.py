"""
build_actual_starts.py
======================
Counts actual race starts per (season, driver_id) for 2014-2026,
derived from results.csv + status.csv + races.csv.

A "start" is a race where the driver was on the grid when the race began.
A DNS (did not start) is not a start.

Method:
1. Load results.csv + status.csv + races.csv.
2. For each (season, round, driver_id) row in results:
   a. Determine whether it was an actual start (see START_RULES).
   b. Add to the driver-season start count.
3. Cross-check against the 23-row verified audit for known DNS cases.
4. Produce data/processed/actual_starts_by_season_driver.csv.

Run:
    python scripts/build_actual_starts.py
"""

from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config


# ============================================================
# 1. RULES — how to interpret status text for start counting
# ============================================================

# Status texts that unambiguously indicate the driver did NOT start
DNS_STATUS_PATTERNS = {
    "did not start",
    "dns",
    "withdrew",
    "withdrawn",
    "did not qualify",
    "dnq",
    "107% rule",
    "excluded from qualifying",       # contested — see note
    "did not pre-qualify",
    "npq",
}

# Status texts that unambiguously indicate the driver DID start
# (whether they finished, retired, were disqualified, or were not classified)
STARTED_PATTERNS = {
    "finished",
    "lap",
    "lapped",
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
    "disqualified",
    "not classified",
    "nc",
    "excluded",
    "did not finish",
    "dnf",
    "out",
}


def is_actual_start(row):
    """
    Determine whether a driver actually started a race.

    Objective race participation evidence takes priority.
    Explicit non-start codes take priority over a numeric position,
    because a DNS driver may still have a recorded grid position.
    """

    status = str(row.get("status", "")).strip().lower()
    pt = str(row.get("position_text", "")).strip().upper()

    laps = pd.to_numeric(row.get("laps"), errors="coerce")
    position = pd.to_numeric(row.get("position"), errors="coerce")

    # STEP 0: Fastest-lap evidence proves participation — even when the
    # 'laps' column is incorrectly zero (e.g., Hülkenberg 2024 São Paulo).
    fastest_lap = pd.to_numeric(row.get("fastestLap"), errors="coerce")
    fastest_lap_time = str(row.get("fastestLapTime", "")).strip()
    if pd.notna(fastest_lap) and fastest_lap > 0:
        return 1
    if fastest_lap_time not in {"", "nan", "None", "\\N"}:
        return 1

    # STEP 1: Positive completed laps prove race participation.
    if pd.notna(laps) and laps > 0:
        return 1

    # STEP 2: These codes indicate a race participation outcome.
    if pt in {"R", "N", "DSQ", "NC", "E"}:
        return 1

    # STEP 3: Explicit non-start codes.
    # Check these BEFORE numeric position.
    if pt in {"W", "F"}:
        return 0

    # STEP 4: Explicit non-start status descriptions.
    if any(pattern in status for pattern in DNS_STATUS_PATTERNS):
        return 0

    # STEP 5: Numeric position is supporting evidence only
    # when no explicit non-start evidence exists.
    if pd.notna(position):
        return 1

    # STEP 6: Other known race participation statuses.
    if any(pattern in status for pattern in STARTED_PATTERNS):
        return 1

    # STEP 7: Conservative fallback.
    return 0


# ============================================================
# 2. LOAD + JOIN
# ============================================================

def load_all():
    results = pd.read_csv(config.KAGGLE_DIR / "results.csv", low_memory=False)
    status = pd.read_csv(config.KAGGLE_DIR / "status.csv")
    races = pd.read_csv(config.KAGGLE_DIR / "races.csv")
    drivers = pd.read_csv(config.KAGGLE_DIR / "drivers.csv")

    # Rename + join
    results = results.rename(columns={
        "raceId": "race_id",
        "driverId": "driver_id",
        "statusId": "status_id",
        "positionText": "position_text",
    })
    status = status.rename(columns={"statusId": "status_id"})
    races = races.rename(columns={"raceId": "race_id", "year": "season",
                                   "round": "round"})
    drivers = drivers.rename(columns={"driverId": "driver_id"})

    results = results.merge(status, on="status_id", how="left")
    results = results.merge(
        races[["race_id", "season", "round"]], on="race_id", how="left"
    )
    results = results.merge(
        drivers[["driver_id", "forename", "surname", "code"]],
        on="driver_id", how="left",
    )
    results["driver_name"] = (
        results["forename"].fillna("") + " " + results["surname"].fillna("")
    ).str.strip()

    # Restrict to 2014-2026
    results = results[
        results["season"].between(2014, 2026)
    ].copy()

    return results


# ============================================================
# 3. COUNT ACTUAL STARTS
# ============================================================

def count_actual_starts(results: pd.DataFrame) -> pd.DataFrame:
    results = results.copy()
    results["is_start"] = results.apply(is_actual_start, axis=1)

    counts = results.groupby(
        ["season", "driver_id"], as_index=False
    ).agg(
        entries=("is_start", "size"),
        actual_starts=("is_start", "sum"),
        not_counted_as_start=("is_start", lambda s: (s == 0).sum()),
        driver_name=("driver_name", "first"),
    )

    counts["meets_threshold"] = (
        counts["actual_starts"] >= config.MIN_DRIVER_STARTS
    ).astype(int)

    return counts.sort_values(["season", "driver_id"]).reset_index(drop=True)

# def adjust_for_audit_missing_dns(counts: pd.DataFrame) -> pd.DataFrame:
#     """
#     Correct actual-start counts for verified DNS cases that have
#     no corresponding row in results.csv.

#     The audit is used only for missing race-result DNS records.
#     DNS records already present in results.csv must not be subtracted twice.
#     """

#     audit_path = config.PROCESSED_DIR / "qualifying_gap_verified_audit.csv"

#     if not audit_path.exists():
#         print("No verified audit found. Skipping missing-result adjustment.")
#         return counts

#     audit = pd.read_csv(audit_path)

#     # Only consider DNS records whose race result is missing.
#     missing_dns = audit[
#         (audit["mismatch_type"] == "MISSING_RACE_RESULT") &
#         (audit["race_start_status"] == "DNS")
#     ].copy()

#     for _, row in missing_dns.iterrows():

#         season = int(row["season"])
#         driver_id = int(row["driverId"])

#         mask = (
#             (counts["season"] == season) &
#             (counts["driver_id"] == driver_id)
#         )

#         if not mask.any():
#             print(
#                 f"WARNING: Missing count row for "
#                 f"{row['driver_name']} ({season})"
#             )
#             continue

#         # Subtract one because this driver did not start this race.
#         counts.loc[mask, "actual_starts"] -= 1

#         print(
#             f"Adjusted {row['driver_name']} ({season}): "
#             f"one verified missing-result DNS excluded."
#         )

#     # Recalculate threshold after adjustments.
#     counts["meets_threshold"] = (
#         counts["actual_starts"] >= config.MIN_DRIVER_STARTS
#     ).astype(int)

#     return counts

# ============================================================
# 4. CROSS-CHECK AGAINST VERIFIED AUDIT
# ============================================================

def cross_check_audit(counts: pd.DataFrame) -> None:
    audit_path = config.PROCESSED_DIR / "qualifying_gap_verified_audit.csv"
    if not audit_path.exists():
        print("Audit file not present — skipping cross-check.")
        return

    audit = pd.read_csv(audit_path)

    dns_rows = audit[audit["race_start_status"] == "DNS"]
    print(f"\nAudit DNS rows: {len(dns_rows)}")
    print(dns_rows[["season", "round", "driver_name",
                     "race_start_status", "mismatch_type"]].to_string(index=False))

    # For each audit DNS, check whether the driver's season count reflects the DNS
    for _, row in dns_rows.iterrows():
        s = int(row["season"])
        d = row["driver_name"]
        season_row = counts[(counts["season"] == s) & (counts["driver_name"] == d)]
        if season_row.empty:
            print(f"  WARN: No count row for {d} in {s}")
            continue
        sr = season_row.iloc[0]
        print(f"  {s} {d}: entries={sr['entries']} starts={sr['actual_starts']} "
              f"not_counted_as_start={sr['not_counted_as_start']} threshold_meets={sr['meets_threshold']}")


# ============================================================
# 5. MAIN
# ============================================================

def main():
    print("=" * 65)
    print("ACTUAL START COUNTER (2014-2026)")
    print("=" * 65)

    results = load_all()
    print(f"\nLoaded {len(results)} result rows (2014-2026)")

    counts = count_actual_starts(results)
    
    print(f"\nCounted {len(counts)} (season, driver) pairs")

    # Save
    out_dir = config.PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "actual_starts_by_season_driver.csv"
    counts.to_csv(out_path, index=False)
    print(f"Wrote -> {out_path}")

    # Reports
    print("\n--- Rows below MIN_DRIVER_STARTS={} ---".format(config.MIN_DRIVER_STARTS))
    below = counts[counts["meets_threshold"] == 0]
    print(below[["season", "driver_id", "driver_name",
                 "entries", "actual_starts", "not_counted_as_start"]]
          .to_string(index=False))

    print("\n--- Season summary (counts per season) ---")
    print(counts.groupby("season").agg(
        total_drivers=("driver_id", "nunique"),
        above_threshold=("meets_threshold", "sum"),
        total_entries=("entries", "sum"),
        total_actual_starts=("actual_starts", "sum"),
        total_not_counted_as_start=("not_counted_as_start", "sum"),
    ).to_string())

    # Display drivers who had entries that were not counted as actual starts.
    print("\n--- Not-counted-as-start list (drivers with not_counted_as_start > 0) ---")
    not_counted = counts[counts["not_counted_as_start"] > 0]
    print(not_counted[["season", "driver_name", "entries", "actual_starts", "not_counted_as_start"]]
          .to_string(index=False))

    cross_check_audit(counts)

    print("\n" + "=" * 65)
    print("START COUNT COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    main()