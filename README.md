## Decisions Locked

| Decision | Value | Rationale |
|---|---|---|
| Training seasons | 2014–2026 (13 seasons) | 2014 = hybrid era start |
| Prediction target | 2027 WDC + WCC | Project goal |
| Backtest year | 2025 | Most recent complete season |
| Data sources | Kaggle 1950–2026 CSV (bulk) + Jolpica API (fallback) | Bulk CSV avoids 500 req/hr limit |
| ATR allocation | 100.0 pre-2021, sliding scale 2021+ | Sliding scale introduced 2021 |
| Testing features | NaN pre-2018 + `has_testing_data` indicator | FastF1 telemetry starts 2018 |
| DNF definition | `position_text == "R"` OR `status` in token list | "Finished"/"+1 Lap" are not DNFs |
| Missing-data policy | Structural → NaN + indicator; accidental → median + indicator | "Absence is a signal" |
| Min starts per season | 5 | Excludes one-off substitutes |
| Monte Carlo runs | 10,000 (seed 42) | Stable probability estimates |
| 2026 regulation break | Acknowledged; `reg_cycle_year` + `winter_rule_change_score` carry it | Model can't "learn away" a rule change |