import pandas as pd
import pytest

from src.api import PredictionRequest
from src.features import (
    apply_weather_by_hour,
    build_festival_prediction_rows,
)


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


def test_weather_by_hour_accepts_mixed_timestamp_and_date_hour_items():
    festival = {
        "temperature": 29,
        "rain_mm": 0,
        "weather_by_hour": [
            {
                "timestamp": "2025-08-01T08:00:00",
                "temperature": 24.5,
                "rain_mm": 0,
            },
            {
                "date": "2025-08-01",
                "hour": 9,
                "temperature": 25.5,
                "rain_mm": 1,
            },
        ],
    }
    rows = pd.DataFrame(
        [
            {"date": "2025-08-01", "hour": 8},
            {"date": "2025-08-01", "hour": 9},
        ]
    )

    result = apply_weather_by_hour(rows, festival)

    assert result["temperature"].tolist() == [24.5, 25.5]
    assert result["rain_mm"].tolist() == [0.0, 1.0]


def test_direct_weather_application_does_not_duplicate_rows_for_duplicate_slot():
    festival = {
        "weather_by_hour": [
            {"date": "2025-08-01", "hour": 8, "temperature": 24, "rain_mm": 0},
            {"date": "2025-08-01", "hour": 8, "temperature": 25, "rain_mm": 0},
        ]
    }
    rows = pd.DataFrame([{"date": "2025-08-01", "hour": 8}])

    result = apply_weather_by_hour(rows, festival)

    assert len(result) == 1
    assert result.iloc[0]["temperature"] == 25


def test_api_rejects_duplicate_weather_slot_even_with_different_key_formats():
    request = {
        "festival_id": "busan_sea_festival",
        "festival_name": "부산바다축제",
        "eventstartdate": "20250801",
        "eventenddate": "20250801",
        "map_x": 128.9666,
        "map_y": 35.0475,
        "nearby_places": [],
        "weather_by_hour": [
            {
                "timestamp": "2025-08-01T08:00:00",
                "temperature": 24,
                "rain_mm": 0,
            },
            {
                "date": "2025-08-01",
                "hour": 8,
                "temperature": 25,
                "rain_mm": 0,
            },
        ],
    }

    with pytest.raises(ValueError, match="중복"):
        PredictionRequest(**request)
