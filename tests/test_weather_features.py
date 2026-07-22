import pandas as pd

from src.features import build_festival_prediction_rows


def test_weather_by_hour_overrides_default_weather_for_matching_slot():
    festival = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "eventstartdate": "20250801",
        "eventenddate": "20250801",
        "start_hour": 8,
        "end_hour": 10,
        "map_x": 128.9666,
        "map_y": 35.0475,
        "temperature": 29,
        "rain_mm": 0,
        "weather_by_hour": [
            {"date": "2025-08-01", "hour": 9, "temperature": 24.5, "rain_mm": 2.0}
        ],
    }

    rows = build_festival_prediction_rows(festival, pd.DataFrame())

    eight = rows[rows["hour"] == 8].iloc[0]
    nine = rows[rows["hour"] == 9].iloc[0]

    assert eight["temperature"] == 29
    assert eight["rain_mm"] == 0
    assert eight["is_rain"] == 0
    assert nine["temperature"] == 24.5
    assert nine["rain_mm"] == 2.0
    assert nine["is_rain"] == 1

