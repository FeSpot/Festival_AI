import pandas as pd
import pytest

import src.features as features
from src.features import (
    build_nearby_place_prediction_rows,
    map_past_events_to_festival,
    normalize_festival_period,
)


FESTIVAL = {
    "festival_id": "festival",
    "festival_name": "테스트 축제",
    "start_date": "2025-08-01",
    "days": 1,
    "start_hour": 8,
    "end_hour": 10,
    "map_x": 129.0,
    "map_y": 35.0,
}


def test_zero_distance_is_preserved():
    nearby = pd.DataFrame(
        [{"place_name": "축제장 입구", "category": "교통", "distance_m": 0}]
    )

    rows = build_nearby_place_prediction_rows(FESTIVAL, nearby)

    assert set(rows["distance_m"]) == {0.0}


def test_past_event_mapping_adds_time_features_without_key_error():
    past = pd.DataFrame([{"timestamp": "2024-08-01 10:00:00"}])

    rows = map_past_events_to_festival(FESTIVAL, past)

    assert rows.iloc[0]["hour"] == 10
    assert rows.iloc[0]["is_lunch_time"] == 0
    assert rows.iloc[0]["is_opening_time"] == 1


def test_period_normalization_rejects_conflicting_date_formats():
    festival = {
        "start_date": "2025-08-01",
        "eventstartdate": "20250802",
        "days": 1,
    }

    with pytest.raises(ValueError, match="시작일"):
        normalize_festival_period(festival)


def test_nearby_rows_are_vectorized_place_major_with_one_weather_merge(
    monkeypatch,
):
    festival = {
        **FESTIVAL,
        "weather_by_hour": [
            {
                "date": "2025-08-01",
                "hour": 9,
                "temperature": 31,
                "rain_mm": 2,
            }
        ],
    }
    nearby = pd.DataFrame(
        [
            {
                "place_name": "장소 A",
                "category": "교통",
                "distance_m": 100,
                "parking_id": "A",
            },
            {
                "place_name": "장소 B",
                "category": "주차",
                "distance_m": 200,
                "parking_id": "B",
            },
            {
                "place_name": "장소 C",
                "category": "카페",
                "distance_m": 300,
                "parking_id": "C",
            },
        ]
    )
    calls = 0
    original = features.apply_weather_by_hour

    def recording_apply_weather(rows, payload):
        nonlocal calls
        calls += 1
        return original(rows, payload)

    monkeypatch.setattr(
        features,
        "apply_weather_by_hour",
        recording_apply_weather,
    )

    rows = build_nearby_place_prediction_rows(festival, nearby)

    assert calls == 1
    assert len(rows) == 6
    assert rows["place_name"].tolist() == [
        "장소 A",
        "장소 A",
        "장소 B",
        "장소 B",
        "장소 C",
        "장소 C",
    ]
    assert rows["hour"].tolist() == [8, 9, 8, 9, 8, 9]
    assert rows["parking_id"].tolist() == ["A", "A", "B", "B", "C", "C"]
    assert rows.loc[rows["hour"].eq(9), "temperature"].eq(31).all()
    assert rows.loc[rows["hour"].eq(9), "is_rain"].eq(1).all()
