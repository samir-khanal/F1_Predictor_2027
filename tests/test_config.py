
import config


def test_training_seasons():
    assert config.TRAIN_SEASONS == list(range(2014, 2027))


def test_prediction_and_backtest():
    assert config.PREDICT_SEASON == 2027
    assert config.BACKTEST_YEAR == 2025


def test_simulation_settings():
    assert config.N_SIMULATIONS == 10_000
    assert config.SEED == 42


def test_feature_schema():
    assert len(config.ALL_COLS) == 32
    assert len(config.ALL_COLS) == len(set(config.ALL_COLS))

    assert len(config.ALL_FEATURE_COLS) == 26
    assert len(config.TARGET_COLS) == 2

    assert set(config.ALL_FEATURE_COLS).isdisjoint(
        config.TARGET_COLS
    )


def test_regulation_cycles():
    assert config.reg_cycle_year(2014) == 1
    assert config.reg_cycle_year(2015) == 2
    assert config.reg_cycle_year(2016) == 3

    assert config.reg_cycle_year(2022) == 1
    assert config.reg_cycle_year(2023) == 2
    assert config.reg_cycle_year(2024) == 3

    assert config.reg_cycle_year(2026) == 1
    assert config.reg_cycle_year(2027) == 2


def test_winter_scores():
    assert config.WINTER_RULE_CHANGE_SCORE[2026] == 3
    assert config.WINTER_RULE_CHANGE_SCORE[2027] == 2


def test_power_unit_changes():
    assert config.POWER_UNIT_REGULATION_CHANGE[2026] == 1
    assert config.POWER_UNIT_REGULATION_CHANGE[2027] == 1


def test_atr_allocation():
    # ATR did not exist before 2021.
    assert config.atr_allocation_percentage(2020, 1) is None

    assert config.atr_allocation_percentage(2021, 1) == 90.0
    assert config.atr_allocation_percentage(2021, 10) == 112.5

    assert config.atr_allocation_percentage(2022, 1) == 70.0
    assert config.atr_allocation_percentage(2022, 10) == 115.0

    assert config.atr_allocation_percentage(2022, None) is None


def test_constructor_normalization():
    assert config.canonical_team_name("Ferrari") == "ferrari"
    assert config.canonical_team_name("Red Bull Racing") == "red_bull"
    assert config.canonical_team_name("Alfa Romeo") == "alfa_romeo"
    assert config.canonical_team_name("Force India") == "force_india"
    assert config.canonical_team_name("Racing Point") == "racing_point"
    assert config.canonical_team_name("Aston Martin") == "aston_martin"


def test_missing_constructor_name():
    assert config.canonical_team_name(None) == ""


def test_historical_points():
    # Standard 2025 winner.
    assert config.get_race_points(1, 2025, 1) == 25

    # 2014 final round: double points.
    assert config.get_race_points(1, 2014, 19) == 50

    # 2014 ordinary round: no double points.
    assert config.get_race_points(1, 2014, 18) == 25

    # Fastest-lap bonus available in 2024.
    assert config.get_race_points(
        1, 2024, 1, fastest_lap_rank=1
    ) == 26

    # No fastest-lap bonus in 2025.
    assert config.get_race_points(
        1, 2025, 1, fastest_lap_rank=1
    ) == 25


def test_sprint_points():
    assert config.get_sprint_points_system(2021) == {
        1: 3, 2: 2, 3: 1
    }

    assert config.get_sprint_points_system(2022)[1] == 8
    assert config.get_sprint_points_system(2022)[8] == 1

    assert config.get_sprint_points_system(2020) == {}
