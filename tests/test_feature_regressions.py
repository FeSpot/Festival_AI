import pandas as pd
import pytest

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
